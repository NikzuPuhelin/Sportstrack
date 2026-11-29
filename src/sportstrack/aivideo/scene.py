"""The tracked play as one continuous, cleaned scene that renderers can draw at any moment.

A tracking log (``tracking.jsonl``) holds what the detectors saw, frame by frame: pixel tracks with fragmenting
IDs from a single broadcast camera (``2d``), or world-space skeletons with persistent Global IDs from a
calibrated rig (``3d``).  Video generators need something else - a smooth, gap-free description of where every
body part is at *any* time (their frame rate is not the camera's), cut into clips of the model's length.  This
module turns the first into the second:

* :func:`load_scene` reads a window of a log into :class:`Person` and :class:`Ball` tracks;
* :meth:`ReplayScene.sample` gives the state at any time, interpolated (so 29.97 fps tracking can drive a 16 fps
  or a 240 fps render);
* :func:`clean_scene` drops unsure joints, bridges short gaps, smooths with a zero-phase filter (offline: no lag)
  and, for fragmented 2D tracks, stitches the pieces of one player back together;
* :func:`score_windows` says which stretches are dense enough to condition a model on.

Everything is NumPy; the scene never needs the video or a model.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..calibration import CameraModel
from ..export import LogFormatError, TrackingLog
from ..skeleton import KP, NUM_KEYPOINTS

K = NUM_KEYPOINTS
BALL_WORDS = ("ball", "puck", "shuttle")
COMPLETE_JOINTS = 13  # of 17: a skeleton this complete can drive a pose model


class SceneError(ValueError):
    """The log cannot be turned into a scene (the message says why)."""


# ----------------------------------------------------------------------------- data


def _nan_min_max(x: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """min and max ignoring NaN; ``NaN`` where everything is (no warning)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmin(x, axis=axis), np.nanmax(x, axis=axis)


@dataclass
class Person:
    """One tracked person on the scene's time grid (``N`` rows; ``NaN`` where unknown)."""

    id: int
    xy: np.ndarray  # (N, 17, 2) pixels of the source picture
    conf: np.ndarray  # (N, 17) 0..1
    bbox: np.ndarray  # (N, 4) pixels (x1, y1, x2, y2)
    team: int | None = None
    colour: tuple[int, int, int] | None = None  # RGB jersey colour, when sampled from the footage
    xyz: np.ndarray | None = None  # (N, 17, 3) metres (3D tracking)
    predicted: np.ndarray | None = None  # (N,) True: no camera saw it, the motion model filled in
    merged_ids: list[int] = field(default_factory=list)  # fragments stitched into this track

    @property
    def present(self) -> np.ndarray:
        """(N,) True where anything is known about the person."""
        out = np.isfinite(self.xy).any(axis=(1, 2)) | np.isfinite(self.bbox).any(axis=1)
        if self.xyz is not None:
            out |= np.isfinite(self.xyz).any(axis=(1, 2))
        return out

    @property
    def rows(self) -> tuple[int, int] | None:
        idx = np.flatnonzero(self.present)
        return (int(idx[0]), int(idx[-1])) if len(idx) else None

    def complete(self, min_joints: int = COMPLETE_JOINTS) -> np.ndarray:
        """(N,) True where at least ``min_joints`` of the 17 joints are known."""
        return np.isfinite(self.xy[:, :, 0]).sum(axis=1) >= min_joints

    def height_px(self) -> np.ndarray:
        """(N,) the person's height in the picture (box height; joints' extent when there is no box)."""
        h = self.bbox[:, 3] - self.bbox[:, 1]
        lo, hi = _nan_min_max(self.xy[:, :, 1], axis=1)
        return np.where(np.isfinite(h), h, hi - lo)


@dataclass
class Ball:
    xy: np.ndarray  # (N, 2) pixels
    observed: np.ndarray  # (N,) True: seen; False: the tracker's prediction
    xyz: np.ndarray | None = None  # (N, 3) metres (3D tracking)


@dataclass
class SceneEvent:
    t: float
    kind: str  # "release", "strike", "possession_start", ...
    player: int | None = None
    detail: str = ""


@dataclass
class PersonState:
    """One person at one instant (what a renderer draws)."""

    id: int
    xy: np.ndarray  # (17, 2)
    conf: np.ndarray  # (17,)
    bbox: np.ndarray  # (4,)
    team: int | None = None
    colour: tuple[int, int, int] | None = None
    xyz: np.ndarray | None = None  # (17, 3)
    predicted: bool = False


@dataclass
class BallState:
    xy: np.ndarray  # (2,)
    observed: bool = True
    xyz: np.ndarray | None = None  # (3,)


@dataclass
class Snapshot:
    t: float
    people: list[PersonState]
    ball: BallState | None


@dataclass
class ReplayScene:
    """A window of a tracking log, ready to be sampled at any time."""

    mode: str  # "2d" | "3d"
    fps: float  # the tracking's own frame rate
    size: tuple[int, int]  # (width, height) of the picture the pixel coordinates belong to
    times: np.ndarray  # (N,) seconds on the log's timeline
    frame_index: np.ndarray  # (N,) the log's frame numbers
    people: list[Person]
    ball: Ball | None = None
    events: list[SceneEvent] = field(default_factory=list)
    cameras: dict[str, CameraModel] = field(default_factory=dict)
    camera_id: str | None = None  # the camera the pixel coordinates are from
    sport: str = "generic"
    source: dict[str, Any] = field(
        default_factory=dict
    )  # provenance: log, window, cleaning applied

    # ------------------------------------------------------------------ shape
    @property
    def n_rows(self) -> int:
        return len(self.times)

    @property
    def t_start(self) -> float:
        return float(self.times[0]) if self.n_rows else 0.0

    @property
    def t_end(self) -> float:
        return float(self.times[-1]) if self.n_rows else 0.0

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start + (1.0 / self.fps if self.n_rows else 0.0)

    @property
    def camera(self) -> CameraModel | None:
        return self.cameras.get(self.camera_id) if self.camera_id else None

    def person(self, pid: int) -> Person | None:
        return next((p for p in self.people if p.id == pid), None)

    # ------------------------------------------------------------------ time
    def _bracket(self, t: float) -> tuple[int, int, float] | None:
        """Rows (i, j) around ``t`` and the weight of j; ``None`` when the tracking says nothing about ``t``."""
        times, n = self.times, self.n_rows
        if n == 0:
            return None
        dt = 1.0 / self.fps
        if t < times[0] - 0.5 * dt or t > times[-1] + 0.5 * dt:
            return None
        i = int(np.searchsorted(times, t, side="right")) - 1
        if i < 0:
            return 0, 0, 0.0
        if i >= n - 1:
            return n - 1, n - 1, 0.0
        gap = float(times[i + 1] - times[i])
        if gap > 2.5 * dt:  # frames were dropped: do not draw bodies across the hole
            near = i if t - times[i] <= times[i + 1] - t else i + 1
            return (near, near, 0.0) if abs(t - times[near]) <= 0.75 * dt else None
        return i, i + 1, float((t - times[i]) / gap)

    def sample(self, t: float) -> Snapshot:
        """Everybody and the ball at time ``t`` (seconds on the log's timeline), interpolated between frames."""
        b = self._bracket(t)
        if b is None:
            return Snapshot(t, [], None)
        i, j, a = b
        people = []
        for p in self.people:
            st = _blend_person(p, i, j, a)
            if st is not None:
                people.append(st)
        return Snapshot(t, people, _blend_ball(self.ball, i, j, a))

    # ------------------------------------------------------------------ windows
    def slice(self, t0: float, t1: float) -> ReplayScene:
        """The rows with ``t0 <= time < t1`` (a cheap copy; people who are not in it are dropped)."""
        keep = np.flatnonzero((self.times >= t0 - 1e-9) & (self.times < t1 - 1e-9))
        if len(keep) == 0:
            return _empty_like(self)
        lo, hi = int(keep[0]), int(keep[-1]) + 1
        people = []
        for p in self.people:
            part = _slice_person(p, lo, hi)
            if part.present.any():
                people.append(part)
        ball = None
        if self.ball is not None:
            ball = Ball(
                self.ball.xy[lo:hi].copy(),
                self.ball.observed[lo:hi].copy(),
                None if self.ball.xyz is None else self.ball.xyz[lo:hi].copy(),
            )
        return ReplayScene(
            self.mode, self.fps, self.size, self.times[lo:hi].copy(), self.frame_index[lo:hi].copy(),
            people, ball, [e for e in self.events if t0 <= e.t < t1], dict(self.cameras), self.camera_id,
            self.sport, dict(self.source),
        )  # fmt: skip


def _empty_like(s: ReplayScene) -> ReplayScene:
    return ReplayScene(
        s.mode, s.fps, s.size, np.zeros(0), np.zeros(0, int), [], None, [], dict(s.cameras), s.camera_id,
        s.sport, dict(s.source),
    )  # fmt: skip


def _slice_person(p: Person, lo: int, hi: int) -> Person:
    return Person(
        p.id, p.xy[lo:hi].copy(), p.conf[lo:hi].copy(), p.bbox[lo:hi].copy(), p.team, p.colour,
        None if p.xyz is None else p.xyz[lo:hi].copy(),
        None if p.predicted is None else p.predicted[lo:hi].copy(), list(p.merged_ids),
    )  # fmt: skip


def _lerp(a: np.ndarray, b: np.ndarray, w: float) -> np.ndarray:
    """Blend two arrays of the same shape: both known -> interpolate; one known -> it, if it is the nearer row."""
    if w <= 0.0:
        return a.copy()
    if w >= 1.0:
        return b.copy()
    out = a * (1.0 - w) + b * w
    only_a, only_b = np.isfinite(a) & ~np.isfinite(b), np.isfinite(b) & ~np.isfinite(a)
    return np.where(
        only_a, a if w < 0.5 else np.nan, np.where(only_b, b if w >= 0.5 else np.nan, out)
    )


def _blend_person(p: Person, i: int, j: int, a: float) -> PersonState | None:
    xy = _lerp(p.xy[i], p.xy[j], a)
    box = _lerp(p.bbox[i], p.bbox[j], a)
    xyz = None if p.xyz is None else _lerp(p.xyz[i], p.xyz[j], a)
    if not (
        np.isfinite(xy).any()
        or np.isfinite(box).any()
        or (xyz is not None and np.isfinite(xyz).any())
    ):
        return None
    nearer = p.conf[i] if a < 0.5 else p.conf[j]
    both_known = np.isfinite(p.xy[i, :, 0]) & np.isfinite(p.xy[j, :, 0])
    conf = np.where(
        np.isfinite(xy[:, 0]), np.where(both_known, np.minimum(p.conf[i], p.conf[j]), nearer), 0.0
    )
    pred = False if p.predicted is None else bool(p.predicted[i if a < 0.5 else j])
    return PersonState(p.id, xy, conf, box, p.team, p.colour, xyz, pred)


def _blend_ball(b: Ball | None, i: int, j: int, a: float) -> BallState | None:
    if b is None:
        return None
    xy = _lerp(b.xy[i], b.xy[j], a)
    xyz = None if b.xyz is None else _lerp(b.xyz[i], b.xyz[j], a)
    if not np.isfinite(xy).all() and not (xyz is not None and np.isfinite(xyz).all()):
        return None
    return BallState(xy, bool(b.observed[i if a < 0.5 else j]), xyz)


# ----------------------------------------------------------------------------- loading


def _nums(x: Any, shape: tuple[int, ...]) -> np.ndarray:
    """A JSON list (``null`` for unknown) as a float array of ``shape``."""
    if x is None:
        return np.full(shape, np.nan)
    flat = [np.nan if v is None else float(v) for v in np.asarray(x, dtype=object).ravel().tolist()]
    return np.asarray(flat, dtype=float).reshape(shape)


def _fps_of(log: TrackingLog, times: np.ndarray) -> float:
    fps = log.metadata.get("fps")
    if fps and float(fps) > 0:
        return float(fps)
    if len(times) > 2:
        d = np.diff(times)
        d = d[d > 0]
        if len(d):
            return float(1.0 / np.median(d))
    return 30.0


def load_scene(
    path: str | Path,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    camera: str | None = None,
    sport: str = "generic",
    rigs: dict[str, CameraModel] | None = None,
) -> ReplayScene:
    """Read the frames of ``path`` with ``start_s <= timestamp < end_s`` into a :class:`ReplayScene`.

    ``camera`` picks the camera whose picture the pixel coordinates belong to (2D logs with several cameras; the
    camera a 3D scene is also projected into).  ``rigs`` supplies camera calibrations for a 3D log whose header has
    none (``sportstrack run`` logs)."""
    try:
        log = TrackingLog(path)
    except LogFormatError as exc:
        raise SceneError(str(exc)) from exc
    t0 = -math.inf if start_s is None else float(start_s)
    t1 = math.inf if end_s is None else float(end_s)
    cams: dict[str, CameraModel] = dict(rigs or {})
    if log.mode == "3d":
        for cid, info in log.cameras.items():
            cal = (info or {}).get("calibration")
            if cal and cid not in cams:
                cams[cid] = CameraModel.from_dict(cal, camera_id=cid)
    cam_id = camera
    if cam_id is None:
        cam_id = next(iter(cams), None) if log.mode == "3d" else (log.camera_ids or [None])[0]
    elif log.mode == "2d" and log.camera_ids and cam_id not in log.camera_ids:
        raise SceneError(f"the log has no camera {cam_id!r}; it has {sorted(log.camera_ids)}")
    if log.mode == "3d" and cam_id is not None and cam_id not in cams:
        raise SceneError(
            f"no calibration for camera {cam_id!r}; the log has {sorted(cams) or 'none'}"
        )

    rows: list[dict[str, Any]] = []
    try:
        for rec in log.raw_frames():
            t = float(rec["timestamp_s"])
            if t < t0:
                continue
            if t >= t1:
                break
            rows.append(rec)
    except LogFormatError as exc:
        raise SceneError(str(exc)) from exc
    if not rows:
        raise SceneError(f"{Path(path).name}: no frames between {t0:g} s and {t1:g} s")

    times = np.array([float(r["timestamp_s"]) for r in rows])
    findex = np.array([int(r["frame_index"]) for r in rows])
    fps = _fps_of(log, times)
    if log.mode == "3d":
        scene = _build_3d(log, rows, times, findex, fps, cams, cam_id)
    else:
        scene = _build_2d(log, rows, times, findex, fps, cam_id)
    scene.sport = sport
    scene.source = {
        "log": str(path),
        "mode": log.mode,
        "window_s": [float(times[0]), float(times[-1])],
        "frames": len(times),
        "camera": cam_id,
        "cleaned": [],
    }
    return scene


def _image_size(
    log: TrackingLog,
    cam_id: str | None,
    cams: dict[str, CameraModel],
    boxes: np.ndarray | None = None,
) -> tuple[int, int]:
    """The size of the picture the pixel coordinates belong to: the calibration, the header, the capture
    settings of a live session - or, failing those, the extent of everything that was detected."""
    if cam_id in cams:
        return tuple(int(v) for v in cams[cam_id].image_size)  # type: ignore[return-value]
    info = (log.cameras.get(cam_id) or {}) if cam_id else {}
    size = info.get("image_size")
    if size:
        return int(size[0]), int(size[1])
    cap = ((log.metadata.get("live") or {}).get("capture") or {}).get(cam_id or "") or {}
    if cap.get("width") and cap.get("height"):
        return int(cap["width"]), int(cap["height"])
    if boxes is not None and np.isfinite(boxes).any():
        x2, y2 = float(np.nanmax(boxes[:, 2])), float(np.nanmax(boxes[:, 3]))
        return int(math.ceil(x2 / 16.0) * 16), int(math.ceil(y2 / 16.0) * 16)
    return 1920, 1080


def _build_2d(log, rows, times, findex, fps, cam_id) -> ReplayScene:
    n = len(rows)
    people: dict[int, dict[str, list]] = {}
    ball_xy = np.full((n, 2), np.nan)
    ball_obs = np.zeros(n, bool)
    for r, rec in enumerate(rows):
        obs = (rec.get("cameras") or {}).get(cam_id) or {}
        for p in obs.get("people", []):
            d = people.setdefault(
                int(p["local_track_id"]), {"row": [], "xy": [], "conf": [], "box": []}
            )
            d["row"].append(r)
            d["xy"].append(_nums(p.get("keypoints_xy"), (K, 2)))
            d["conf"].append(_nums(p.get("keypoint_confidence"), (K,)))
            d["box"].append(_nums(p.get("bbox_xyxy"), (4,)))
        best = None
        for b in obs.get("ball_tracks", []):
            if b.get("primary") or best is None:
                best = b
        if best is not None:
            ball_xy[r] = _nums(best.get("center_xy"), (2,))
            ball_obs[r] = bool(best.get("observed", True))
        else:  # a detector's ball (no tracker in this log)
            cands = [
                e
                for e in obs.get("equipment", [])
                if any(w in str(e.get("label", "")) for w in BALL_WORDS)
            ]
            if cands:
                e = max(cands, key=lambda c: float(c.get("score") or 0.0))
                ball_xy[r] = _nums(e.get("center_xy"), (2,))
                ball_obs[r] = True
    persons = []
    for pid, d in sorted(people.items()):
        xy = np.full((n, K, 2), np.nan)
        conf = np.zeros((n, K))
        box = np.full((n, 4), np.nan)
        rr = np.asarray(d["row"])
        xy[rr] = np.stack(d["xy"])
        conf[rr] = np.nan_to_num(np.stack(d["conf"]), nan=0.0)
        box[rr] = np.stack(d["box"])
        xy[conf == 0.0] = np.nan  # a joint the detector did not find carries no position
        persons.append(Person(pid, xy, conf, box))
    ball = Ball(ball_xy, ball_obs) if np.isfinite(ball_xy).any() else None
    size = _image_size(
        log, cam_id, {}, np.concatenate([p.bbox for p in persons]) if persons else None
    )
    return ReplayScene("2d", fps, size, times, findex, persons, ball, [], {}, cam_id)


def _build_3d(log, rows, times, findex, fps, cams, cam_id) -> ReplayScene:
    n = len(rows)
    cam = cams.get(cam_id) if cam_id else None
    people: dict[int, dict[str, list]] = {}
    ball_xyz = np.full((n, 3), np.nan)
    ball_obs = np.zeros(n, bool)
    events: list[SceneEvent] = []
    seen_events: set[tuple] = set()
    for r, rec in enumerate(rows):
        for p in rec.get("players", []):
            d = people.setdefault(
                int(p["global_id"]), {"row": [], "xyz": [], "conf": [], "pred": [], "team": None}
            )
            d["row"].append(r)
            d["xyz"].append(_nums(p.get("keypoints_xyz"), (K, 3)))
            d["conf"].append(_nums(p.get("keypoint_confidence"), (K,)))
            d["pred"].append(bool(p.get("predicted", False)))
            if p.get("team") is not None:
                d["team"] = int(p["team"])
        balls = [
            e
            for e in rec.get("equipment", [])
            if any(w in str(e.get("label", "")) for w in BALL_WORDS)
        ]
        if balls:
            e = max(balls, key=lambda c: (bool(c.get("observed")), float(c.get("score") or 0.0)))
            ball_xyz[r] = _nums(e.get("xyz"), (3,))
            ball_obs[r] = bool(e.get("observed", True))
        for ev in rec.get("events", []):
            key = (ev.get("type"), ev.get("frame_index"), ev.get("player_id"))
            if key not in seen_events:
                seen_events.add(key)
                events.append(SceneEvent(float(ev["timestamp_s"]), str(ev["type"]), int(ev["player_id"]),
                                         str(ev.get("keypoint", ""))))  # fmt: skip
    persons = []
    for pid, d in sorted(people.items()):
        xyz = np.full((n, K, 3), np.nan)
        conf = np.zeros((n, K))
        pred = np.zeros(n, bool)
        rr = np.asarray(d["row"])
        xyz[rr] = np.stack(d["xyz"])
        conf[rr] = np.nan_to_num(np.stack(d["conf"]), nan=0.0)
        pred[rr] = d["pred"]
        xy = np.full((n, K, 2), np.nan)
        box = np.full((n, 4), np.nan)
        if cam is not None:
            xy, box, conf = _project_person(cam, xyz, conf)
        persons.append(Person(pid, xy, conf, box, d["team"], None, xyz, pred))
    ball_xy = np.full((n, 2), np.nan)
    ball = None
    if np.isfinite(ball_xyz).any():
        if cam is not None:
            ok = np.isfinite(ball_xyz).all(axis=1)
            if ok.any():
                uv, front = cam.project(ball_xyz[ok]), cam.depth(ball_xyz[ok]) > 0.05
                uv[~front] = np.nan
                ball_xy[ok] = uv
        ball = Ball(ball_xy, ball_obs, ball_xyz)
    size = _image_size(log, cam_id, cams)
    return ReplayScene("3d", fps, size, times, findex, persons, ball, events, cams, cam_id)


def _project_person(cam: CameraModel, xyz: np.ndarray, conf: np.ndarray):
    """3D joints (N, 17, 3) -> the camera's pixels, with a box around them; joints behind it are dropped."""
    n = xyz.shape[0]
    flat = xyz.reshape(-1, 3)
    ok = np.isfinite(flat).all(axis=1)
    xy = np.full((n * K, 2), np.nan)
    if ok.any():
        uv = cam.project(flat[ok])
        uv[cam.depth(flat[ok]) <= 0.05] = np.nan
        xy[ok] = uv
    xy = xy.reshape(n, K, 2)
    conf = np.where(np.isfinite(xy[:, :, 0]), conf, 0.0)
    lo, hi = _nan_min_max(xy, axis=1)
    pad = 0.08 * _nan_min_max(hi - lo, axis=1)[1][:, None]
    box = np.concatenate([lo - pad, hi + pad], axis=1)
    box[~np.isfinite(xy[:, :, 0]).any(axis=1)] = np.nan
    return xy, box, conf


# ----------------------------------------------------------------------------- cleaning


def gate(scene: ReplayScene, min_conf: float = 0.3) -> ReplayScene:
    """Forget joints the detector was not sure about."""
    for p in scene.people:
        weak = ~(p.conf >= min_conf)
        p.xy[np.repeat(weak[:, :, None], 2, axis=2)] = np.nan
    return scene


def _fill_run_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linear interpolation across runs of NaN of at most ``max_gap`` rows with known values on both sides.
    ``x`` is (N, M); the columns are independent."""
    n, m = x.shape
    out = x.copy()
    idx = np.arange(n)
    for c in range(m):
        col = out[:, c]
        known = np.flatnonzero(np.isfinite(col))
        if len(known) < 2:
            continue
        gaps = np.flatnonzero(np.diff(known) > 1)
        for g in gaps:
            a, b = known[g], known[g + 1]
            if b - a - 1 <= max_gap:
                col[a + 1 : b] = np.interp(idx[a + 1 : b], [a, b], [col[a], col[b]])
    return out


def fill_gaps(scene: ReplayScene, max_gap_s: float = 0.25) -> ReplayScene:
    """Bridge short holes (a joint lost for a few frames) so a skeleton does not flicker."""
    max_gap = max(1, round(max_gap_s * scene.fps))
    for p in scene.people:
        n = p.xy.shape[0]
        filled = _fill_run_gaps(p.xy.reshape(n, -1), max_gap).reshape(p.xy.shape)
        newly = np.isfinite(filled[:, :, 0]) & ~np.isfinite(p.xy[:, :, 0])
        p.conf = np.where(newly, np.maximum(p.conf, 0.35), p.conf)
        p.xy = filled
        p.bbox = _fill_run_gaps(p.bbox, max_gap)
        if p.xyz is not None:
            p.xyz = _fill_run_gaps(p.xyz.reshape(n, -1), max_gap).reshape(p.xyz.shape)
    if scene.ball is not None:
        scene.ball.xy = _fill_run_gaps(scene.ball.xy, max_gap)
        if scene.ball.xyz is not None:
            scene.ball.xyz = _fill_run_gaps(scene.ball.xyz, max_gap)
    return scene


def clean_ball(
    scene: ReplayScene,
    max_jump_frac: float = 0.08,
    max_speed_mps: float = 50.0,
    min_run: int = 4,
    link_gap: int = 3,
    observed_only: bool = True,
) -> ReplayScene:
    """Keep only the stretches of the ball track that hang together.

    A detector that looks for a small ball in broadcast footage finds other things too - a helmet, a logo, the
    sideline ball - so the track jumps across the picture.  Sightings (the tracker's own predictions are dropped
    unless ``observed_only`` is off) are linked while they are within ``link_gap`` rows and no further apart than
    ``max_jump_frac`` of the picture width (2D) or ``max_speed_mps`` (3D); runs shorter than ``min_run`` rows are
    forgotten.  What is left is a ball that moved like a ball."""
    b = scene.ball
    if b is None:
        return scene
    use_xyz = b.xyz is not None and np.isfinite(b.xyz).any()
    pos = b.xyz if use_xyz else b.xy
    ok = np.isfinite(pos).all(axis=1)
    if observed_only:
        ok &= b.observed
    limit = max_speed_mps / scene.fps if use_xyz else max_jump_frac * scene.size[0]
    rows = np.flatnonzero(ok)
    keep = np.zeros(len(pos), bool)
    run = [int(rows[0])] if len(rows) else []
    runs: list[list[int]] = []
    for r in rows[1:]:
        r = int(r)
        gap = r - run[-1]
        step = float(np.linalg.norm(pos[r] - pos[run[-1]]))
        if gap <= link_gap and step <= limit * gap:
            run.append(r)
        else:
            runs.append(run)
            run = [r]
    if run:
        runs.append(run)
    for rn in runs:
        if len(rn) >= min_run:
            keep[rn] = True
    b.xy = np.where(keep[:, None], b.xy, np.nan)
    if b.xyz is not None:
        b.xyz = np.where(keep[:, None], b.xyz, np.nan)
    b.observed = b.observed & keep
    return scene


def _smooth_known(x: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """Weighted Gaussian smoothing along axis 0 that only touches what is known (NaN stays NaN)."""
    known = np.isfinite(x)
    ww = np.where(known, w, 0.0)
    x0 = np.where(known, x, 0.0)
    num = gaussian_filter1d(x0 * ww, sigma, axis=0, mode="constant")
    den = gaussian_filter1d(ww, sigma, axis=0, mode="constant")
    with np.errstate(all="ignore"):
        out = num / den
    return np.where(known & (den > 1e-9), out, np.nan)


def smooth(scene: ReplayScene, sigma_s: float = 0.04) -> ReplayScene:
    """Zero-phase smoothing of every track: jitter goes, the timing of fast moves stays (no lag)."""
    sigma = sigma_s * scene.fps
    if sigma < 0.3:
        return scene
    for p in scene.people:
        w = np.maximum(p.conf, 0.05)[:, :, None] * np.ones((1, 1, 2))
        p.xy = _smooth_known(p.xy, w, sigma)
        p.bbox = _smooth_known(p.bbox, np.ones_like(p.bbox), sigma)
        if p.xyz is not None:
            p.xyz = _smooth_known(
                p.xyz, np.maximum(p.conf, 0.05)[:, :, None] * np.ones((1, 1, 3)), sigma
            )
    if scene.ball is not None:
        scene.ball.xy = _smooth_known(scene.ball.xy, np.ones_like(scene.ball.xy), sigma * 0.6)
        if scene.ball.xyz is not None:
            scene.ball.xyz = _smooth_known(
                scene.ball.xyz, np.ones_like(scene.ball.xyz), sigma * 0.6
            )
    return scene


def _centre_height(p: Person, row: int) -> tuple[np.ndarray, float] | None:
    """Where (box centre, else mean of the joints) and how tall a person is in one row."""
    box = p.bbox[row]
    if np.isfinite(box).all():
        return np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0]), max(
            float(box[3] - box[1]), 1.0
        )
    pts = p.xy[row]
    pts = pts[np.isfinite(pts[:, 0])]
    if len(pts) == 0:
        return None
    return pts.mean(axis=0), max(float(np.ptp(pts[:, 1])) + 1.0, 1.0)


def _end_state(p: Person, rows: tuple[int, int]):
    """(centre, height, velocity px/row) at the last row of a track."""
    last = _centre_height(p, rows[1])
    if last is None:
        return None
    vel = np.zeros(2)
    for r in range(rows[1] - 1, max(rows[0] - 1, rows[1] - 6), -1):
        prev = _centre_height(p, r)
        if prev is not None:
            vel = (last[0] - prev[0]) / (rows[1] - r)
            break
    return last[0], last[1], vel


def stitch_tracks(scene: ReplayScene, max_gap_s: float = 0.6, max_cost: float = 0.7) -> ReplayScene:
    """Join the fragments of one person that a tracker broke apart (2D logs: every occlusion gives a new ID).

    A track that ends is joined to one that starts within ``max_gap_s`` close to where the first would be by now
    and about as tall - the cheapest compatible pair first, repeatedly.  Conservative: when in doubt the
    fragments stay apart (they are drawn the same either way; joining matters for following one player and for
    smoothing)."""
    if scene.mode != "2d" or len(scene.people) < 2:
        return scene
    max_gap = max(1, round(max_gap_s * scene.fps))
    people = list(scene.people)
    while True:
        rows = [p.rows for p in people]
        ends = [None if r is None else _end_state(p, r) for p, r in zip(people, rows, strict=True)]
        starts = [
            None if r is None else _centre_height(p, r[0])
            for p, r in zip(people, rows, strict=True)
        ]
        best: tuple[float, int, int] | None = None
        for ia, (ra, ea) in enumerate(zip(rows, ends, strict=True)):
            if ra is None or ea is None:
                continue
            for ib, (rb, sb) in enumerate(zip(rows, starts, strict=True)):
                if ib == ia or rb is None or sb is None:
                    continue
                gap = rb[0] - ra[1]
                if gap < 1 or gap > max_gap:
                    continue
                ratio = sb[1] / ea[1]
                if not 0.6 <= ratio <= 1.0 / 0.6:
                    continue
                pred = ea[0] + ea[2] * gap
                cost = float(
                    np.linalg.norm(pred - sb[0]) / max(ea[1], sb[1])
                    + 0.3 * abs(math.log(ratio))
                    + 0.15 * gap / max_gap
                )
                if cost < max_cost and (best is None or cost < best[0]):
                    best = (cost, ia, ib)
        if best is None:
            break
        _, ia, ib = best
        a, b = people[ia], people[ib]
        take = b.present
        a.xy[take], a.conf[take], a.bbox[take] = b.xy[take], b.conf[take], b.bbox[take]
        if a.xyz is not None and b.xyz is not None:
            a.xyz[take] = b.xyz[take]
        a.merged_ids += [b.id, *b.merged_ids]
        people.pop(ib)
    scene.people = people
    return scene


def clean_scene(
    scene: ReplayScene,
    *,
    min_conf: float = 0.3,
    stitch: bool = True,
    max_gap_s: float = 0.25,
    sigma_s: float = 0.04,
) -> ReplayScene:
    """Gate weak joints, stitch fragments, bridge short gaps, smooth - in that order (recorded in ``source``)."""
    n0 = len(scene.people)
    gate(scene, min_conf)
    if stitch:
        stitch_tracks(scene)
    seen = int(np.isfinite(scene.ball.xy[:, 0]).sum()) if scene.ball is not None else 0
    clean_ball(scene)
    kept = int(np.isfinite(scene.ball.xy[:, 0]).sum()) if scene.ball is not None else 0
    fill_gaps(scene, max_gap_s)
    smooth(scene, sigma_s)
    scene.source["cleaned"] = [
        f"gate(min_conf={min_conf})",
        *([f"stitch({n0} -> {len(scene.people)} tracks)"] if stitch and scene.mode == "2d" else []),
        *([f"clean_ball({seen} -> {kept} sightings)"] if scene.ball is not None else []),
        f"fill_gaps({max_gap_s} s)",
        f"smooth({sigma_s} s)",
    ]
    return scene


# ----------------------------------------------------------------------------- how good is a stretch of tracking?


@dataclass
class WindowScore:
    """How well a stretch of tracking can condition a video model (a heuristic, 0..1)."""

    t0: float
    t1: float
    score: float
    coverage: float  # share of frames with at least one complete skeleton
    people: float  # mean number of complete skeletons per frame
    ball: float  # share of frames with the ball known
    continuity: float  # 1 = every person is one unbroken track; lower = fragmented
    scale: float  # median person height / picture height of complete skeletons

    def to_dict(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in self.__dict__.items()}


def score_window(scene: ReplayScene, t0: float, t1: float) -> WindowScore:
    part = scene.slice(t0, t1)
    n = part.n_rows
    if n == 0 or not part.people:
        return WindowScore(t0, t1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    complete = np.stack([p.complete() for p in part.people])  # (P, N)
    per_frame = complete.sum(axis=0)
    coverage = float((per_frame >= 1).mean())
    mean_people = float(per_frame.mean())
    ball = 0.0
    if part.ball is not None:
        ball = float((np.isfinite(part.ball.xy[:, 0]) & part.ball.observed).mean())
    # fragmentation: track pieces per person visible at once (1.0 = one piece each)
    visible = np.stack([p.present for p in part.people]).sum(axis=0)
    pieces = len(part.people)
    peak = max(1.0, float(np.percentile(visible, 90))) if visible.size else 1.0
    continuity = float(min(1.0, peak / max(pieces, 1.0)))
    heights = np.concatenate([p.height_px()[c] for p, c in zip(part.people, complete, strict=True)])
    heights = heights[np.isfinite(heights)]
    scale = float(np.median(heights) / max(part.size[1], 1)) if len(heights) else 0.0
    # people under ~4 % of the picture's height are too small for a pose model to use at all, from ~16 % they are fine
    size_ok = float(np.clip((scale - 0.04) / 0.12, 0.0, 1.0))
    people_ok = float(min(1.0, mean_people / 2.0))
    score = 0.3 * coverage + 0.15 * people_ok + 0.15 * ball + 0.15 * continuity + 0.25 * size_ok
    return WindowScore(t0, t1, score, coverage, mean_people, ball, continuity, scale)


def score_windows(
    scene: ReplayScene, length_s: float, hop_s: float | None = None
) -> list[WindowScore]:
    """Score every window of ``length_s`` seconds (hopping by ``hop_s``, default a quarter of it)."""
    if scene.n_rows == 0:
        return []
    hop = hop_s or max(length_s / 4.0, 1.0 / scene.fps)
    out = []
    t = scene.t_start
    while t + length_s <= scene.t_end + 1.0 / scene.fps + 1e-9:
        out.append(score_window(scene, t, t + length_s))
        t += hop
    if not out:  # a scene shorter than one window: score what there is
        out.append(score_window(scene, scene.t_start, scene.t_end + 1.0 / scene.fps))
    return out


def best_windows(windows: Iterable[WindowScore], top: int = 5) -> list[WindowScore]:
    """The ``top`` highest-scoring windows that do not overlap each other."""
    chosen: list[WindowScore] = []
    for w in sorted(windows, key=lambda w: -w.score):
        if all(w.t1 <= c.t0 or w.t0 >= c.t1 for c in chosen):
            chosen.append(w)
        if len(chosen) >= top:
            break
    return sorted(chosen, key=lambda w: w.t0)


__all__ = [
    "KP",
    "Ball",
    "BallState",
    "Person",
    "PersonState",
    "ReplayScene",
    "SceneError",
    "SceneEvent",
    "Snapshot",
    "WindowScore",
    "best_windows",
    "clean_ball",
    "clean_scene",
    "fill_gaps",
    "gate",
    "load_scene",
    "score_window",
    "score_windows",
    "smooth",
    "stitch_tracks",
]

"""Where the replay's camera is: the broadcast picture, a smooth follow-camera crop, or a virtual 3D camera.

A *view* turns the scene at time ``t`` into what a renderer draws (:class:`DrawFrame`): every person's joints in
*output* pixels, the ball, and - when the view is a real 3D camera - its calibration, so depth and field lines
can be drawn too.

``source``        the picture the tracking was made on (all of it, or a cover-crop of it for another aspect)
``follow[:what]`` a crop that follows the action, the ball, a group or one player and zooms to fit them - small
                  players in a wide shot become big enough for a pose model (2D and 3D tracking)
``orbit[:what]``  a virtual 3D camera circling the action (3D tracking only)
``camera:<id>``   one of the rig's calibrated cameras, at the output size (3D tracking only)

Camera paths are computed offline, so they can look ahead: they are smoothed without lag.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..calibration import CameraModel, look_at
from ..skeleton import KP
from .scene import ReplayScene, SceneError, Snapshot
from .sports import Sport

Size = tuple[int, int]
HIPS = [KP["left_hip"], KP["right_hip"]]


# ----------------------------------------------------------------------------- what a renderer draws


@dataclass
class DrawPerson:
    id: int
    kp: np.ndarray  # (17, 2) output pixels (NaN = not known)
    conf: np.ndarray  # (17,)
    bbox: np.ndarray  # (4,) output pixels
    team: int | None = None
    colour: tuple[int, int, int] | None = None
    depth: np.ndarray | None = None  # (17,) metres along the optical axis (3D views)
    predicted: bool = False

    @property
    def height_px(self) -> float:
        h = float(self.bbox[3] - self.bbox[1])
        if np.isfinite(h) and h > 0:
            return h
        ys = self.kp[:, 1][np.isfinite(self.kp[:, 1])]
        return float(ys.max() - ys.min()) if len(ys) > 1 else float("nan")


@dataclass
class DrawBall:
    xy: np.ndarray  # (2,)
    radius: float  # pixels
    observed: bool = True
    depth: float | None = None
    world: np.ndarray | None = None  # (3,) metres, 3D tracking


@dataclass
class DrawFrame:
    t: float
    size: Size
    people: list[DrawPerson]
    ball: DrawBall | None = None
    camera: CameraModel | None = None  # 3D views: the camera at this instant (output pixels)
    window: tuple[float, float, float, float] | None = None  # the part of the source picture shown

    @property
    def person_px(self) -> float:
        """A typical person's height in this frame, in pixels (sets how thick lines are drawn)."""
        hs = [p.height_px for p in self.people if np.isfinite(p.height_px) and p.height_px > 4]
        return float(np.median(hs)) if hs else 0.25 * self.size[1]


def _root(xy: np.ndarray) -> np.ndarray | None:
    hips = xy[HIPS]
    hips = hips[np.isfinite(hips[:, 0])]
    if len(hips):
        return hips.mean(axis=0)
    pts = xy[np.isfinite(xy[:, 0])]
    return pts.mean(axis=0) if len(pts) else None


def _bbox_of(kp: np.ndarray, pad: float = 0.08) -> np.ndarray:
    ok = np.isfinite(kp[:, 0])
    if not ok.any():
        return np.full(4, np.nan)
    lo, hi = kp[ok].min(axis=0), kp[ok].max(axis=0)
    m = pad * float(max(hi[0] - lo[0], hi[1] - lo[1], 1.0))
    return np.array([lo[0] - m, lo[1] - m, hi[0] + m, hi[1] + m])


class View:
    """Base class: ``prepare`` once per scene, then ``frame`` for any time."""

    name = "view"

    def __init__(self, size: Size):
        self.size = (int(size[0]), int(size[1]))

    def prepare(self, scene: ReplayScene) -> View:
        return self

    def frame(self, scene: ReplayScene, t: float) -> DrawFrame:  # pragma: no cover - interface
        raise NotImplementedError

    def window(self, scene: ReplayScene, t: float) -> tuple[float, float, float, float] | None:
        """The part of the source picture this view shows at ``t`` (to crop the real video the same way)."""
        return None

    # -- trails: where something was a moment ago, as this view sees it now
    native = "xy"  # what a trail point is stored as: source pixels ("xy") or world metres ("xyz")

    def map_native(
        self, scene: ReplayScene, t_now: float, pts: np.ndarray
    ) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def trail_xy(
        self, scene: ReplayScene, t_now: float, times, who: int | str = "ball"
    ) -> np.ndarray:
        """Output pixels (M, 2) of the ball (``"ball"``) or a person's hips (their id) at each of ``times``, as
        the camera of ``t_now`` sees them; NaN where unknown."""
        pts = np.full((len(times), 3 if self.native == "xyz" else 2), np.nan)
        for k, tp in enumerate(times):
            snap = scene.sample(float(tp))
            if who == "ball":
                if snap.ball is not None:
                    v = snap.ball.xyz if self.native == "xyz" else snap.ball.xy
                    if v is not None:
                        pts[k] = v
                continue
            for s in snap.people:
                if s.id == who:
                    src = s.xyz if self.native == "xyz" else s.xy
                    if src is not None:
                        h = src[HIPS]
                        h = h[np.isfinite(h).all(axis=1)]
                        if len(h):
                            pts[k] = h.mean(axis=0)
        return self.map_native(scene, t_now, pts)


def _affine_camera(
    cam: CameraModel | None, sx: float, sy: float, ox: float, oy: float, size: Size
) -> CameraModel | None:
    """The same camera seen through a crop / scale of its picture: ``out = in * s + o``."""
    if cam is None:
        return None
    K = cam.K.copy()
    K[0, :] = K[0, :] * sx
    K[1, :] = K[1, :] * sy
    K[0, 2] += ox
    K[1, 2] += oy
    return CameraModel(cam.camera_id, size, K, cam.dist, cam.R, cam.t)


def _draw_from_snapshot(
    scene: ReplayScene, snap: Snapshot, size: Size, sx: float, sy: float, ox: float, oy: float,
    sport: Sport | None, cam_out: CameraModel | None,
) -> DrawFrame:  # fmt: skip
    """Map source-picture pixels to output pixels (``out = in * s + o``) for everyone in the snapshot."""
    scale = np.array([sx, sy])
    off = np.array([ox, oy])
    people = []
    for s in snap.people:
        kp = s.xy * scale + off
        box = s.bbox * np.array([sx, sy, sx, sy]) + np.array([ox, oy, ox, oy])
        if not np.isfinite(box).all():
            box = _bbox_of(kp)
        depth = None
        if s.xyz is not None and scene.camera is not None:
            d = scene.camera.depth(np.nan_to_num(s.xyz.reshape(-1, 3), nan=0.0)).copy()
            d[~np.isfinite(s.xyz).all(axis=1)] = np.nan
            depth = d
        people.append(DrawPerson(s.id, kp, s.conf, box, s.team, s.colour, depth, s.predicted))
    ball = None
    if snap.ball is not None:
        xy = snap.ball.xy * scale + off
        if np.isfinite(xy).all():
            person_px = float(
                np.median(
                    [p.height_px for p in people if np.isfinite(p.height_px)] or [0.25 * size[1]]
                )
            )
            diameter = sport.ball_m if sport else 0.22
            r = max(2.5, 0.5 * diameter / 1.8 * person_px)
            depth_b = None
            if (
                snap.ball.xyz is not None
                and scene.camera is not None
                and np.isfinite(snap.ball.xyz).all()
            ):
                depth_b = float(scene.camera.depth(snap.ball.xyz)[0])
                if cam_out is not None and depth_b > 0.1:
                    r = max(2.5, 0.5 * diameter * cam_out.focal / depth_b)
            ball = DrawBall(xy, r, snap.ball.observed, depth_b, snap.ball.xyz)
    return DrawFrame(snap.t, size, people, ball, cam_out)


# ----------------------------------------------------------------------------- the picture the tracking was made on


class SourceView(View):
    """The source picture at the output size.  ``fit``: ``stretch``, ``cover`` (crop the overflow), ``contain``
    (letterbox) or ``auto`` (stretch when the aspect ratios are within 6 %, else cover)."""

    name = "source"

    def __init__(self, size: Size, fit: str = "auto", sport: Sport | None = None):
        super().__init__(size)
        if fit not in ("auto", "stretch", "cover", "contain"):
            raise ValueError("fit must be auto, stretch, cover or contain")
        self.fit, self.sport = fit, sport
        self._map = (1.0, 1.0, 0.0, 0.0)

    def prepare(self, scene: ReplayScene) -> SourceView:
        W, H = scene.size
        w, h = self.size
        fit = self.fit
        if fit == "auto":
            fit = "stretch" if abs((w / h) / (W / H) - 1.0) < 0.06 else "cover"
        if fit == "stretch":
            self._map = (w / W, h / H, 0.0, 0.0)
        else:
            s = max(w / W, h / H) if fit == "cover" else min(w / W, h / H)
            self._map = (s, s, (w - W * s) / 2.0, (h - H * s) / 2.0)
        return self

    def window(self, scene: ReplayScene, t: float):
        sx, sy, ox, oy = self._map
        w, h = self.size
        return (-ox / sx, -oy / sy, (w - ox) / sx, (h - oy) / sy)

    def map_native(self, scene: ReplayScene, t_now: float, pts: np.ndarray) -> np.ndarray:
        sx, sy, ox, oy = self._map
        return pts * np.array([sx, sy]) + np.array([ox, oy])

    def frame(self, scene: ReplayScene, t: float) -> DrawFrame:
        sx, sy, ox, oy = self._map
        cam = _affine_camera(scene.camera, sx, sy, ox, oy, self.size)
        fr = _draw_from_snapshot(scene, scene.sample(t), self.size, sx, sy, ox, oy, self.sport, cam)
        fr.window = self.window(scene, t)
        return fr


# ----------------------------------------------------------------------------- a crop that follows the action


def _fill_nan(x: np.ndarray) -> np.ndarray:
    """Hold the nearest known value across NaN rows (1-D or 2-D along axis 0)."""
    x = x.copy()
    n = x.shape[0]
    if x.ndim == 1:
        x = x[:, None]
        squeeze = True
    else:
        squeeze = False
    idx = np.arange(n)
    for c in range(x.shape[1]):
        ok = np.isfinite(x[:, c])
        if ok.any():
            x[:, c] = np.interp(idx, idx[ok], x[ok, c])
    return x[:, 0] if squeeze else x


class FollowView(View):
    """A crop of the source picture that follows the action (or the ball, a group, one player), zooming so what
    matters fills it.  ``target``: ``auto`` (the ball and the players around it), ``ball``, ``group`` (everybody
    with a skeleton) or ``player:<id>``."""

    name = "follow"

    def __init__(
        self, size: Size, target: str = "auto", margin: float = 1.5, min_frac: float = 0.3,
        smooth_s: float = 0.7, sport: Sport | None = None,
    ):  # fmt: skip
        super().__init__(size)
        self.target, self.margin, self.min_frac, self.smooth_s, self.sport = (
            target,
            margin,
            min_frac,
            smooth_s,
            sport,
        )
        self._path: np.ndarray | None = None  # (N, 3): centre x, centre y, window height
        self._times: np.ndarray | None = None

    # -- the raw target of every row
    def _subjects(self, scene: ReplayScene, r: int):
        """(centre (2,), extent box (4,)) of what the window must contain in row ``r``; ``None`` = nobody."""
        W = scene.size[0]
        roots, boxes, ids = [], [], []
        for p in scene.people:
            if not p.complete(8)[r] and not np.isfinite(p.bbox[r]).all():
                continue
            root = _root(p.xy[r]) if np.isfinite(p.xy[r, :, 0]).any() else None
            box = p.bbox[r] if np.isfinite(p.bbox[r]).all() else _bbox_of(p.xy[r], 0.0)
            if root is None and np.isfinite(box).all():
                root = np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0])
            if root is None:
                continue
            roots.append(root)
            boxes.append(box)
            ids.append(p.id)
        if not roots:
            return None
        roots_a, boxes_a = np.array(roots), np.array(boxes)
        tgt = self.target
        if tgt.startswith("player:"):
            pid = int(tgt.split(":", 1)[1])
            keep = [k for k, i in enumerate(ids) if i == pid]
            if not keep:
                return None
            k = keep[0]
            b = boxes_a[k]
            return roots_a[k], b
        ball = None
        if scene.ball is not None and np.isfinite(scene.ball.xy[r]).all():
            ball = scene.ball.xy[r]
        med_h = float(np.median(boxes_a[:, 3] - boxes_a[:, 1]))
        if tgt == "group" or (tgt in ("auto", "ball") and ball is None):
            sel = np.arange(len(roots))
            centre = np.median(roots_a, axis=0)
        else:  # the action: the ball and the people close to it
            d = np.linalg.norm(roots_a - ball, axis=1)
            near = np.flatnonzero(d <= max(2.5 * med_h, 0.12 * W))
            sel = near if len(near) else np.argsort(d)[:2]
            centre = ball if tgt == "ball" else 0.5 * ball + 0.5 * roots_a[sel].mean(axis=0)
            if tgt == "ball":
                sel = sel[:2]
        box = np.array(
            [
                boxes_a[sel, 0].min(),
                boxes_a[sel, 1].min(),
                boxes_a[sel, 2].max(),
                boxes_a[sel, 3].max(),
            ]
        )
        if ball is not None and tgt in ("auto", "ball"):
            box = np.array(
                [
                    min(box[0], ball[0]),
                    min(box[1], ball[1]),
                    max(box[2], ball[0]),
                    max(box[3], ball[1]),
                ]
            )
        return centre, box

    def prepare(self, scene: ReplayScene) -> FollowView:
        W, H = scene.size
        w, h = self.size
        aspect = w / h
        n = scene.n_rows
        centre = np.full((n, 2), np.nan)
        height = np.full(n, np.nan)
        for r in range(n):
            s = self._subjects(scene, r)
            if s is None:
                continue
            c, box = s
            need = max((box[3] - box[1]) * self.margin, (box[2] - box[0]) * self.margin / aspect)
            centre[r] = c
            height[r] = max(need, self.min_frac * H)
        if not np.isfinite(centre).any():
            raise SceneError("nobody to follow: the tracking has no usable person in this window")
        sigma = max(self.smooth_s * scene.fps, 0.1)
        centre = gaussian_filter1d(_fill_nan(centre), sigma, axis=0, mode="nearest")
        logh = gaussian_filter1d(np.log(_fill_nan(height)), sigma * 1.5, mode="nearest")
        hh = np.minimum(np.exp(logh), min(H, W / aspect))
        ww = hh * aspect
        cx = np.clip(centre[:, 0], ww / 2.0, W - ww / 2.0)
        cy = np.clip(centre[:, 1], hh / 2.0, H - hh / 2.0)
        self._path = np.stack([cx, cy, hh], axis=1)
        self._times = scene.times.copy()
        return self

    def _params(self, t: float) -> tuple[float, float, float]:
        if self._path is None or self._times is None:
            raise RuntimeError("call prepare() first")
        cx = float(np.interp(t, self._times, self._path[:, 0]))
        cy = float(np.interp(t, self._times, self._path[:, 1]))
        hh = float(np.interp(t, self._times, self._path[:, 2]))
        return cx, cy, hh

    def window(self, scene: ReplayScene, t: float):
        cx, cy, hh = self._params(t)
        ww = hh * self.size[0] / self.size[1]
        return (cx - ww / 2.0, cy - hh / 2.0, cx + ww / 2.0, cy + hh / 2.0)

    def map_native(self, scene: ReplayScene, t_now: float, pts: np.ndarray) -> np.ndarray:
        x0, y0, _, y1 = self.window(scene, t_now)
        return (pts - np.array([x0, y0])) * (self.size[1] / (y1 - y0))

    def frame(self, scene: ReplayScene, t: float) -> DrawFrame:
        x0, y0, x1, y1 = self.window(scene, t)
        s = self.size[1] / (y1 - y0)
        ox, oy = -x0 * s, -y0 * s
        cam = _affine_camera(scene.camera, s, s, ox, oy, self.size)
        fr = _draw_from_snapshot(scene, scene.sample(t), self.size, s, s, ox, oy, self.sport, cam)
        fr.window = (x0, y0, x1, y1)
        return fr


# ----------------------------------------------------------------------------- virtual 3D cameras


def _nan_to_filled(x: np.ndarray, sigma: float) -> np.ndarray:
    return gaussian_filter1d(_fill_nan(x), sigma, axis=0, mode="nearest")


class TargetTrack:
    """A smooth 3D point that follows the ball, a group, the action or one player (metres)."""

    def __init__(self, scene: ReplayScene, spec: str = "action", smooth_s: float = 0.5):
        if scene.mode != "3d":
            raise SceneError("a virtual camera needs 3D tracking (a calibrated multi-camera log)")
        n = scene.n_rows
        roots = np.full((len(scene.people), n, 3), np.nan)
        for k, p in enumerate(scene.people):
            if p.xyz is None:
                continue
            hips = p.xyz[:, HIPS, :]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                roots[k] = np.nanmean(hips, axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            group = np.nanmedian(roots, axis=0) if len(roots) else np.full((n, 3), np.nan)
        ball = (
            scene.ball.xyz
            if scene.ball is not None and scene.ball.xyz is not None
            else np.full((n, 3), np.nan)
        )
        if spec.startswith("player:"):
            pid = int(spec.split(":", 1)[1])
            idx = [k for k, p in enumerate(scene.people) if p.id == pid or pid in p.merged_ids]
            if not idx:
                raise SceneError(f"no player {pid} in this window")
            pts = roots[idx[0]]
        elif spec == "ball":
            pts = np.where(np.isfinite(ball), ball, group)
        elif spec == "group":
            pts = group
        elif spec == "action":
            pts = np.where(
                np.isfinite(ball),
                0.6 * ball + 0.4 * np.where(np.isfinite(group), group, ball),
                group,
            )
        else:
            raise ValueError(f"unknown target {spec!r}: ball, group, action or player:<id>")
        if not np.isfinite(pts).any():
            raise SceneError("nothing to aim the camera at: no 3D positions in this window")
        sigma = max(smooth_s * scene.fps, 0.1)
        self._times = scene.times.copy()
        self._pts = _nan_to_filled(pts, sigma)

    def at(self, t: float) -> np.ndarray:
        return np.array([np.interp(t, self._times, self._pts[:, k]) for k in range(3)])


def camera_from_pose(
    eye: np.ndarray, aim: np.ndarray, size: Size, fov_deg: float, camera_id: str = "virtual"
) -> CameraModel:
    """A camera at ``eye`` looking at ``aim`` (z up) with a vertical field of view of ``fov_deg``."""
    w, h = size
    f = 0.5 * h / math.tan(math.radians(fov_deg) / 2.0)
    K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
    R, t = look_at(np.asarray(eye, float), np.asarray(aim, float))
    return CameraModel(camera_id, (w, h), K, np.zeros(5), R, t)


class CameraPath:
    """Where a virtual camera is at every time (``prepare`` once, then ``camera_at``)."""

    def prepare(self, scene: ReplayScene) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def camera_at(self, t: float, size: Size) -> CameraModel:  # pragma: no cover - interface
        raise NotImplementedError


class OrbitPath(CameraPath):
    """Circle the target at ``radius`` metres, ``elevation_deg`` above the ground, ``degrees_per_s`` per second."""

    def __init__(
        self, target: str = "action", radius: float = 16.0, elevation_deg: float = 25.0,
        azimuth_deg: float = 200.0, degrees_per_s: float = 10.0, fov_deg: float = 38.0, aim_height: float = 1.0,
        smooth_s: float = 0.6,
    ):  # fmt: skip
        if not 0.0 <= elevation_deg <= 80.0:
            raise ValueError("elevation must be between 0 and 80 degrees")
        self.target, self.radius, self.elevation = target, radius, elevation_deg
        self.azimuth0, self.dps, self.fov, self.aim_height, self.smooth_s = (
            azimuth_deg,
            degrees_per_s,
            fov_deg,
            aim_height,
            smooth_s,
        )
        self._track: TargetTrack | None = None
        self._t0 = 0.0

    def prepare(self, scene: ReplayScene) -> None:
        self._track = TargetTrack(scene, self.target, self.smooth_s)
        self._t0 = scene.t_start

    def camera_at(self, t: float, size: Size) -> CameraModel:
        if self._track is None:
            raise RuntimeError("call prepare() first")
        tgt = self._track.at(t)
        az = math.radians(self.azimuth0 + self.dps * (t - self._t0))
        el = math.radians(self.elevation)
        eye = tgt + self.radius * np.array(
            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]
        )
        eye[2] = max(eye[2], 1.2)
        return camera_from_pose(eye, tgt + np.array([0.0, 0.0, self.aim_height]), size, self.fov)


class ChasePath(CameraPath):
    """A camera at a fixed offset (world axes, metres) from the target - a sideline or press-box angle that
    keeps the action in frame."""

    def __init__(self, target: str = "action", offset: tuple[float, float, float] = (-4.0, -22.0, 9.0),
                 fov_deg: float = 34.0, aim_height: float = 1.0, smooth_s: float = 0.8):  # fmt: skip
        self.target, self.offset, self.fov, self.aim_height, self.smooth_s = (
            target,
            np.array(offset, float),
            fov_deg,
            aim_height,
            smooth_s,
        )
        self._track: TargetTrack | None = None

    def prepare(self, scene: ReplayScene) -> None:
        self._track = TargetTrack(scene, self.target, self.smooth_s)

    def camera_at(self, t: float, size: Size) -> CameraModel:
        if self._track is None:
            raise RuntimeError("call prepare() first")
        tgt = self._track.at(t)
        return camera_from_pose(
            tgt + self.offset, tgt + np.array([0.0, 0.0, self.aim_height]), size, self.fov
        )


class StaticPath(CameraPath):
    """One of the rig's cameras, as it is."""

    def __init__(self, camera_id: str):
        self.camera_id = camera_id
        self._cam: CameraModel | None = None

    def prepare(self, scene: ReplayScene) -> None:
        if self.camera_id not in scene.cameras:
            raise SceneError(
                f"no calibrated camera {self.camera_id!r}; the scene has {sorted(scene.cameras) or 'none'}"
            )
        self._cam = scene.cameras[self.camera_id]

    def camera_at(self, t: float, size: Size) -> CameraModel:
        if self._cam is None:
            raise RuntimeError("call prepare() first")
        c = self._cam
        sx, sy = size[0] / c.image_size[0], size[1] / c.image_size[1]
        return _affine_camera(c, sx, sy, 0.0, 0.0, size)  # type: ignore[return-value]


class CameraView(View):
    """The 3D tracking seen through a camera that moves along ``path``."""

    name = "camera"
    native = "xyz"

    def __init__(self, size: Size, path: CameraPath, sport: Sport | None = None):
        super().__init__(size)
        self.path, self.sport = path, sport

    def map_native(self, scene: ReplayScene, t_now: float, pts: np.ndarray) -> np.ndarray:
        return _project(self.path.camera_at(t_now, self.size), pts)[0]

    def prepare(self, scene: ReplayScene) -> CameraView:
        if scene.mode != "3d":
            raise SceneError("a virtual camera needs 3D tracking (a calibrated multi-camera log)")
        self.path.prepare(scene)
        return self

    def frame(self, scene: ReplayScene, t: float) -> DrawFrame:
        cam = self.path.camera_at(t, self.size)
        snap = scene.sample(t)
        people = []
        for s in snap.people:
            if s.xyz is None:
                continue
            kp, depth = _project(cam, s.xyz)
            people.append(
                DrawPerson(
                    s.id,
                    kp,
                    np.where(np.isfinite(kp[:, 0]), s.conf, 0.0),
                    _bbox_of(kp),
                    s.team,
                    s.colour,
                    depth,
                    s.predicted,
                )
            )
        ball = None
        if snap.ball is not None and snap.ball.xyz is not None and np.isfinite(snap.ball.xyz).all():
            xy, depth = _project(cam, snap.ball.xyz[None, :])
            if np.isfinite(xy).all():
                diameter = self.sport.ball_m if self.sport else 0.22
                ball = DrawBall(
                    xy[0],
                    max(2.5, 0.5 * diameter * cam.focal / float(depth[0])),
                    snap.ball.observed,
                    float(depth[0]),
                    snap.ball.xyz,
                )
        return DrawFrame(t, self.size, people, ball, cam, None)


def _project(cam: CameraModel, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World points (M, 3) -> output pixels and depth; NaN for unknown points and points behind the camera."""
    pts = np.asarray(xyz, float).reshape(-1, 3)
    ok = np.isfinite(pts).all(axis=1)
    kp = np.full((len(pts), 2), np.nan)
    depth = np.full(len(pts), np.nan)
    if ok.any():
        d = cam.depth(pts[ok])
        uv = cam.project(pts[ok])
        front = d > 0.3
        uv[~front] = np.nan
        kp[ok] = uv
        depth[ok] = np.where(front, d, np.nan)
    return kp, depth


# ----------------------------------------------------------------------------- choosing a view


def make_view(
    spec: str,
    scene: ReplayScene,
    size: Size,
    *,
    sport: Sport | None = None,
    fit: str = "auto",
    orbit_radius: float = 16.0,
    elevation: float = 25.0,
    orbit_speed: float = 10.0,
    fov: float = 38.0,
) -> View:
    """``source`` | ``follow[:ball|group|auto|player:ID]`` | ``orbit[:ball|group|action|player:ID]`` |
    ``chase[:...]`` | ``camera:<id>``; returned prepared for ``scene``."""
    kind, _, rest = spec.partition(":")
    kind = kind.strip().lower()
    if kind == "source":
        view: View = SourceView(size, fit, sport)
    elif kind == "follow":
        view = FollowView(size, rest or "auto", sport=sport)
    elif kind == "orbit":
        view = CameraView(
            size,
            OrbitPath(rest or "action", orbit_radius, elevation, 200.0, orbit_speed, fov),
            sport,
        )
    elif kind == "chase":
        view = CameraView(size, ChasePath(rest or "action", fov_deg=fov), sport)
    elif kind == "camera":
        if not rest:
            raise ValueError("camera:<id> needs a camera id, e.g. camera:cam2")
        view = CameraView(size, StaticPath(rest), sport)
    else:
        raise ValueError(
            f"unknown view {spec!r}: source, follow[:what], orbit[:what], chase[:what] or camera:<id>"
        )
    return view.prepare(scene)


__all__ = [
    "CameraPath",
    "CameraView",
    "ChasePath",
    "DrawBall",
    "DrawFrame",
    "DrawPerson",
    "FollowView",
    "OrbitPath",
    "SourceView",
    "StaticPath",
    "TargetTrack",
    "View",
    "camera_from_pose",
    "make_view",
]

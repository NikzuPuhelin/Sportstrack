"""The pictures a video model is conditioned on, drawn from the tracking.

=========  ==============================================================  ===============================
kind       what it is                                                      for
=========  ==============================================================  ===============================
``pose``   OpenPose-palette skeletons on black (:mod:`.openpose`)          pose-conditioned models
``boxes``  flat-coloured boxes for people (team colour) and the ball       layout / box-conditioned models
``proxy``  a plain "previs": filled bodies in jersey colours, the ball,    video-to-video restyle (the
           shadows, a field - what the play looks like without textures    model paints the textures)
``depth``  synthetic depth, near = bright (3D views only)                  depth-conditioned models
``trail``  where the ball and the nearest players were a moment ago        trajectory-aware prompting
``topdown``  the tactical map: field, players with IDs, ball (3D only)     tactics, a second reference
=========  ==============================================================  ===============================

Every function takes a :class:`~sportstrack.aivideo.views.DrawFrame` (so it does not care whether the camera is
the broadcast picture, a follow crop or a virtual camera) and returns an ``(h, w, 3)`` BGR ``uint8`` image, ready
for a video writer.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np

from ..skeleton import KP
from ..viz.palette import BALL_RGB, id_rgb, team_rgb
from . import openpose
from .scene import ReplayScene
from .sports import Sport, get_sport
from .views import DrawBall, DrawFrame, DrawPerson, View

CONTROL_KINDS = ("pose", "boxes", "proxy", "depth", "trail", "topdown")
RGB = tuple[int, int, int]


class RenderError(ValueError):
    """A control picture cannot be made from this scene / view (the message says why)."""


def _bgr(rgb: RGB) -> tuple[int, int, int]:
    return int(rgb[2]), int(rgb[1]), int(rgb[0])


def person_rgb(p: DrawPerson) -> RGB:
    """The colour of a person: their jersey (sampled from the footage), their team's, or their own."""
    return p.colour if p.colour is not None else team_rgb(p.team, p.id)


def _mix(a: RGB, b: RGB, w: float) -> RGB:
    return (
        int(a[0] * (1 - w) + b[0] * w),
        int(a[1] * (1 - w) + b[1] * w),
        int(a[2] * (1 - w) + b[2] * w),
    )


# ----------------------------------------------------------------------------- pose


def render_pose(
    fr: DrawFrame, min_conf: float = 0.3, stick: float | None = None, min_person_px: float = 20.0
):
    """OpenPose-style skeletons.  Thickness follows the people's size (4 px is the reference for ~400 px tall
    people); people smaller than ``min_person_px`` are left out - a model cannot use a dot."""
    w, h = fr.size
    canvas = np.zeros((h, w, 3), np.uint8)
    s = stick if stick is not None else float(np.clip(0.011 * fr.person_px, 1.5, 6.0))
    people = []
    for p in fr.people:
        if np.isfinite(p.height_px) and p.height_px < min_person_px:
            continue
        pts, ok = openpose.coco_to_openpose(p.kp, p.conf, min_conf)
        if ok.sum() >= 3:
            people.append((pts, ok))
    return openpose.draw_people(canvas, people, s)


# ----------------------------------------------------------------------------- boxes


def render_boxes(fr: DrawFrame, sport: Sport | None = None) -> np.ndarray:
    """Flat boxes: people in their team colour (far ones first, so near ones cover them), the ball in yellow."""
    w, h = fr.size
    canvas = np.zeros((h, w, 3), np.uint8)
    order = sorted(fr.people, key=lambda p: float(p.bbox[3]) if np.isfinite(p.bbox[3]) else -1.0)
    for p in order:
        b = p.bbox
        if not np.isfinite(b).all():
            continue
        x1, y1, x2, y2 = (round(v) for v in b)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), _bgr(person_rgb(p)), thickness=-1)
    if fr.ball is not None:
        r = int(max(3, fr.ball.radius * 1.4))
        x, y = int(fr.ball.xy[0]), int(fr.ball.xy[1])
        cv2.rectangle(canvas, (x - r, y - r), (x + r, y + r), _bgr(BALL_RGB), thickness=-1)
    return canvas


# ----------------------------------------------------------------------------- ground (3D views)


def ground_depth(cam, size: tuple[int, int]) -> np.ndarray:
    """Depth along the optical axis of the ground plane (z = 0) at every pixel; ``inf`` above the horizon.
    (Lens distortion is ignored: virtual cameras have none, and a rig's is small after the crop.)"""
    w, h = size
    u, v = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
    K = cam.K
    xn, yn = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    # world direction of the ray through (xn, yn, 1); the camera centre is C
    R = cam.R.astype(np.float32)
    dz = R[0, 2] * xn + R[1, 2] * yn + R[2, 2]
    cz = float(cam.center[2])
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -cz / dz
    s = np.where(np.isfinite(s) & (s > 0), s, np.inf).astype(np.float32)
    return s  # (x_cam, y_cam, 1) * s has camera z = s


def _line_world(img: np.ndarray, cam, pts: np.ndarray, color, thickness: int) -> None:
    uv = cam.project(pts)
    front = cam.depth(pts) > 0.4
    for i in range(len(pts) - 1):
        if front[i] and front[i + 1] and np.abs(uv[[i, i + 1]]).max() < 1e5:
            cv2.line(
                img,
                (int(uv[i, 0]), int(uv[i, 1])),
                (int(uv[i + 1, 0]), int(uv[i + 1, 1])),
                color,
                thickness,
                cv2.LINE_AA,
            )


def _densify(poly: np.ndarray, step: float = 2.0) -> np.ndarray:
    """A polyline with points every ``step`` metres (so a straight field line survives a perspective camera)."""
    out = [poly[0]]
    for a, b in itertools.pairwise(poly):
        n = max(1, int(np.linalg.norm(b - a) / step))
        out.extend(a + (b - a) * (k / n) for k in range(1, n + 1))
    return np.array(out)


# ----------------------------------------------------------------------------- proxy (previs)

SKIN = (198, 150, 120)
SKY = (38, 44, 58)


def _background(
    fr: DrawFrame, sport: Sport, field_origin: tuple[float, float], lines: bool
) -> np.ndarray:
    w, h = fr.size
    ground = np.array(_bgr(sport.ground_rgb), np.float32)
    if fr.camera is not None:
        gd = ground_depth(fr.camera, fr.size)
        shade = np.clip(1.18 - np.where(np.isfinite(gd), gd, 0.0) / 220.0, 0.55, 1.18)
        img = ground[None, None, :] * shade[:, :, None]
        img = np.where(
            np.isfinite(gd)[:, :, None], img, np.array(_bgr(SKY), np.float32)[None, None, :]
        )
        img = np.clip(img, 0, 255).astype(np.uint8)
        if lines and sport.field_m is not None:
            ox, oy = field_origin
            for poly in sport.lines():
                _line_world(
                    img, fr.camera, _densify(poly + np.array([ox, oy, 0.0])), (225, 235, 225), 2
                )
        return img
    img = np.empty((h, w, 3), np.float32)
    img[:] = ground
    img[: h // 6] *= 0.78
    return np.clip(img, 0, 255).astype(np.uint8)


def _capsule(img, p0, p1, w0: float, w1: float, color) -> None:
    """A limb: a line of width ``w`` with round ends."""
    if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
        return
    a = (int(p0[0]), int(p0[1]))
    b = (int(p1[0]), int(p1[1]))
    cv2.line(img, a, b, color, max(1, round((w0 + w1) / 2)), cv2.LINE_AA)
    cv2.circle(img, a, max(1, round(w0 / 2)), color, -1, cv2.LINE_AA)
    cv2.circle(img, b, max(1, round(w1 / 2)), color, -1, cv2.LINE_AA)


def _drawable(p: DrawPerson) -> bool:
    """Enough of a body to draw: three known joints (with a shadow and everything)."""
    return int((np.isfinite(p.kp[:, 0]) & (p.conf >= 0.3)).sum()) >= 3


def _draw_person(
    img: np.ndarray, p: DrawPerson, sport: Sport, scale_px: float | None = None
) -> None:
    kp = p.kp
    ok = np.isfinite(kp[:, 0]) & (p.conf >= 0.3)
    if ok.sum() < 3:
        return
    h = scale_px if scale_px else p.height_px
    if not np.isfinite(h) or h < 8:
        return
    jersey = person_rgb(p)
    jersey_bgr = _bgr(jersey)
    pants = _bgr(
        _mix(jersey, (235, 235, 235), 0.6)
        if sport.name == "football"
        else _mix(jersey, (30, 30, 40), 0.6)
    )
    skin = _bgr(SKIN)

    def pt(name: str) -> np.ndarray:
        i = KP[name]
        return kp[i] if ok[i] else np.array([np.nan, np.nan])

    ls, rs, lh, rh = pt("left_shoulder"), pt("right_shoulder"), pt("left_hip"), pt("right_hip")
    # legs, then torso, then arms and head: the order a body hides itself in
    for side in ("left", "right"):
        hip, knee, ankle = pt(f"{side}_hip"), pt(f"{side}_knee"), pt(f"{side}_ankle")
        _capsule(img, hip, knee, 0.085 * h, 0.07 * h, pants)
        _capsule(img, knee, ankle, 0.07 * h, 0.055 * h, pants)
        if np.isfinite(ankle).all():
            cv2.ellipse(
                img,
                (int(ankle[0]), int(ankle[1])),
                (max(2, int(0.045 * h)), max(1, int(0.025 * h))),
                0,
                0,
                360,
                (35, 35, 40),
                -1,
                cv2.LINE_AA,
            )
    torso = np.array([ls, rs, rh, lh])
    if np.isfinite(torso).all():
        cv2.fillConvexPoly(img, torso.astype(np.int32), jersey_bgr, cv2.LINE_AA)
        mid_s, mid_h = (ls + rs) / 2.0, (lh + rh) / 2.0
        cv2.line(
            img,
            (int(mid_s[0]), int(mid_s[1])),
            (int(mid_h[0]), int(mid_h[1])),
            jersey_bgr,
            max(2, int(0.13 * h)),
            cv2.LINE_AA,
        )
    elif np.isfinite(ls).all() and np.isfinite(lh).all():
        _capsule(img, ls, lh, 0.12 * h, 0.12 * h, jersey_bgr)
    elif np.isfinite(rs).all() and np.isfinite(rh).all():
        _capsule(img, rs, rh, 0.12 * h, 0.12 * h, jersey_bgr)
    for side in ("left", "right"):
        sh, el, wr = pt(f"{side}_shoulder"), pt(f"{side}_elbow"), pt(f"{side}_wrist")
        _capsule(img, sh, el, 0.065 * h, 0.055 * h, jersey_bgr)
        _capsule(
            img, el, wr, 0.055 * h, 0.045 * h, skin if sport.name != "football" else jersey_bgr
        )
        if np.isfinite(wr).all():
            cv2.circle(img, (int(wr[0]), int(wr[1])), max(1, int(0.03 * h)), skin, -1, cv2.LINE_AA)
    head_pts = np.array([pt(n) for n in ("nose", "left_ear", "right_ear", "left_eye", "right_eye")])
    head_pts = head_pts[np.isfinite(head_pts[:, 0])]
    centre = head_pts.mean(axis=0) if len(head_pts) else None
    if centre is None and np.isfinite(ls).all() and np.isfinite(rs).all():
        centre = (ls + rs) / 2.0 - np.array([0.0, 0.12 * h])
    if centre is not None:
        helmet = _bgr(_mix(jersey, (255, 255, 255), 0.25)) if sport.name == "football" else skin
        cv2.circle(
            img, (int(centre[0]), int(centre[1])), max(2, int(0.075 * h)), helmet, -1, cv2.LINE_AA
        )


def _feet(p: DrawPerson) -> np.ndarray | None:
    a = p.kp[[KP["left_ankle"], KP["right_ankle"]]]
    a = a[np.isfinite(a[:, 0])]
    if len(a):
        return a.mean(axis=0)
    if np.isfinite(p.bbox).all():
        return np.array([(p.bbox[0] + p.bbox[2]) / 2.0, p.bbox[3]])
    return None


def _sort_key(p: DrawPerson) -> float:
    if p.depth is not None and np.isfinite(p.depth).any():
        return -float(np.nanmean(p.depth))  # far first
    f = _feet(p)
    return float(f[1]) if f is not None else -1.0  # nearer = lower in the picture


def render_proxy(
    fr: DrawFrame,
    sport: Sport | None = None,
    field_origin: tuple[float, float] = (0.0, 0.0),
    lines: bool = True,
) -> np.ndarray:
    """The play as a plain 3D-previs picture: bodies as shaded capsules in jersey colours, the ball, shadows, the
    ground (and its lines when a 3D camera and a field are known).  No textures: that is the model's job."""
    sport = sport or get_sport("generic")
    img = _background(fr, sport, field_origin, lines)
    _w, _h = fr.size
    shadow = np.zeros_like(img)
    for p in fr.people:
        f = _feet(p)
        ph = p.height_px
        if f is None or not np.isfinite(ph) or ph < 8 or not _drawable(p):
            continue
        cv2.ellipse(
            shadow,
            (int(f[0]), int(f[1])),
            (max(2, int(0.2 * ph)), max(1, int(0.05 * ph))),
            0,
            0,
            360,
            (255, 255, 255),
            -1,
            cv2.LINE_AA,
        )
    if fr.ball is not None:
        r = fr.ball.radius
        sx, sy = fr.ball.xy
        if fr.camera is not None and fr.ball.world is not None:
            g = fr.camera.project(np.array([[fr.ball.world[0], fr.ball.world[1], 0.0]]))[0]
            if np.isfinite(g).all():
                sx, sy = g
        cv2.ellipse(
            shadow,
            (int(sx), int(sy)),
            (max(2, int(1.2 * r)), max(1, int(0.45 * r))),
            0,
            0,
            360,
            (255, 255, 255),
            -1,
            cv2.LINE_AA,
        )
    mask = shadow[:, :, 0:1].astype(np.float32) / 255.0
    img = np.clip(img.astype(np.float32) * (1.0 - 0.38 * mask), 0, 255).astype(np.uint8)
    for p in sorted(fr.people, key=_sort_key):
        _draw_person(img, p, sport)
    if fr.ball is not None:
        x, y, r = int(fr.ball.xy[0]), int(fr.ball.xy[1]), max(2, int(fr.ball.radius))
        col = _bgr(sport.ball_rgb)
        cv2.circle(img, (x, y), r, col, -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), r, (20, 20, 20), 1, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------- depth


# body parts as (joint a, joint b, width a, width b) in metres
_BODY = (
    ("left_hip", "left_knee", 0.16, 0.12), ("right_hip", "right_knee", 0.16, 0.12),
    ("left_knee", "left_ankle", 0.12, 0.09), ("right_knee", "right_ankle", 0.12, 0.09),
    ("left_shoulder", "left_elbow", 0.10, 0.08), ("right_shoulder", "right_elbow", 0.10, 0.08),
    ("left_elbow", "left_wrist", 0.08, 0.07), ("right_elbow", "right_wrist", 0.08, 0.07),
)  # fmt: skip


def render_depth(
    fr: DrawFrame, near: float = 2.0, far: float = 120.0, gamma: float = 0.7
) -> np.ndarray:
    """Synthetic depth (inverse depth, near = white, the convention of depth-conditioned models): the ground
    plane from the camera, bodies as capsules in front of it.  ``near`` / ``far`` are metres and should be fixed
    for a whole clip, so the picture does not pulse."""
    cam = fr.camera
    if cam is None:
        raise RenderError(
            "depth needs a 3D view (a calibrated or virtual camera); 2D tracking has no depth"
        )
    _w, _h = fr.size
    gd = ground_depth(cam, fr.size)
    buf = np.where(np.isfinite(gd), 1.0 / np.maximum(gd, 1e-3), 0.0).astype(np.float32)
    prims: list[tuple[float, str, tuple]] = []
    f = cam.focal
    for p in fr.people:
        if p.depth is None:
            continue
        d = p.depth
        for a, b, wa, wb in _BODY:
            ia, ib = KP[a], KP[b]
            if np.isfinite(p.kp[[ia, ib], 0]).all() and np.isfinite(d[[ia, ib]]).all():
                dm = float((d[ia] + d[ib]) / 2.0)
                prims.append((dm, "limb", (p.kp[ia], p.kp[ib], wa * f / d[ia], wb * f / d[ib])))
        sh = [KP["left_shoulder"], KP["right_shoulder"], KP["right_hip"], KP["left_hip"]]
        if np.isfinite(p.kp[sh, 0]).all() and np.isfinite(d[sh]).all():
            prims.append((float(d[sh].mean()), "torso", (p.kp[sh], 0.3 * f / float(d[sh].mean()))))
        head = [
            KP[n]
            for n in ("nose", "left_ear", "right_ear")
            if np.isfinite(p.kp[KP[n], 0]) and np.isfinite(d[KP[n]])
        ]
        if head:
            dh = float(np.mean(d[head]))
            prims.append((dh, "head", (p.kp[head].mean(axis=0), 0.12 * f / dh)))
    if fr.ball is not None and fr.ball.depth and fr.ball.depth > 0.3:
        prims.append((fr.ball.depth, "ball", (fr.ball.xy, fr.ball.radius)))
    for depth, kind, args in sorted(prims, key=lambda x: -x[0]):
        val = float(1.0 / max(depth, 1e-3))
        if kind == "limb":
            _capsule(buf, args[0], args[1], max(1.0, args[2]), max(1.0, args[3]), val)
        elif kind == "torso":
            cv2.fillConvexPoly(buf, args[0].astype(np.int32), val)
            m, bm = (args[0][0] + args[0][1]) / 2.0, (args[0][2] + args[0][3]) / 2.0
            cv2.line(
                buf, (int(m[0]), int(m[1])), (int(bm[0]), int(bm[1])), val, max(2, int(args[1]))
            )
        else:
            cv2.circle(buf, (int(args[0][0]), int(args[0][1])), max(1, int(args[1])), val, -1)
    lo, hi = 1.0 / far, 1.0 / near
    v = np.clip((buf - lo) / (hi - lo), 0.0, 1.0) ** gamma
    g = (v * 255.0).astype(np.uint8)
    return np.dstack([g, g, g])


# ----------------------------------------------------------------------------- trails


def render_trail(
    view: View,
    scene: ReplayScene,
    t: float,
    fr: DrawFrame,
    seconds: float = 1.2,
    n_players: int = 5,
    steps: int = 14,
) -> np.ndarray:
    """The ball's path over the last ``seconds`` (bright, thick at the head) and the paths of the ``n_players``
    people nearest the ball, as this view sees them now - the motion a model should not lose."""
    w, h = fr.size
    img = np.zeros((h, w, 3), np.uint8)
    times = t - np.linspace(seconds, 0.0, steps)
    times = times[times >= scene.t_start - 1e-9]
    if len(times) < 2:
        return img

    def trail(pts: np.ndarray, rgb: RGB, thick: float) -> None:
        for i in range(len(pts) - 1):
            if np.isfinite(pts[[i, i + 1]]).all():
                a = (i + 1) / (len(pts) - 1)
                col = _bgr(_mix((40, 40, 40), rgb, 0.25 + 0.75 * a))
                cv2.line(
                    img,
                    tuple(int(v) for v in pts[i]),
                    tuple(int(v) for v in pts[i + 1]),
                    col,
                    max(1, round(thick * (0.4 + 0.6 * a))),
                    cv2.LINE_AA,
                )

    ref = fr.ball.xy if fr.ball is not None else None
    people = sorted(
        (p for p in fr.people if _feet(p) is not None),
        key=lambda p: float(np.linalg.norm(_feet(p) - ref)) if ref is not None else -p.height_px,
    )[:n_players]
    scale = max(1.0, fr.person_px / 80.0)
    for p in people:
        trail(view.trail_xy(scene, t, times, p.id), person_rgb(p), 2.0 * scale)
    if fr.ball is not None:
        trail(view.trail_xy(scene, t, times, "ball"), BALL_RGB, max(3.0, fr.ball.radius * 1.2))
        cv2.circle(
            img,
            (int(fr.ball.xy[0]), int(fr.ball.xy[1])),
            max(3, int(fr.ball.radius)),
            _bgr(BALL_RGB),
            -1,
            cv2.LINE_AA,
        )
    return img


# ----------------------------------------------------------------------------- top-down tactical map


class TopDownRenderer:
    """The play from above (3D tracking): the field, every player as a dot in their team colour with the ID,
    the ball and its recent path.  World x runs along the picture, y up; the scale is the same both ways."""

    def __init__(
        self, scene: ReplayScene, size: tuple[int, int], sport: Sport, field_origin: tuple[float, float] = (0.0, 0.0),
        trail_s: float = 1.2,
    ):  # fmt: skip
        if scene.mode != "3d":
            raise RenderError("the top-down map needs 3D tracking (world positions)")
        self.scene, self.size, self.sport, self.origin, self.trail_s = (
            scene,
            size,
            sport,
            field_origin,
            trail_s,
        )
        pts = []
        for p in scene.people:
            if p.xyz is not None:
                hips = p.xyz[:, [KP["left_hip"], KP["right_hip"]], :2].reshape(-1, 2)
                pts.append(hips[np.isfinite(hips).all(axis=1)])
        if scene.ball is not None and scene.ball.xyz is not None:
            b = scene.ball.xyz[:, :2]
            pts.append(b[np.isfinite(b).all(axis=1)])
        pts_a = np.concatenate(pts) if pts else np.zeros((0, 2))
        if sport.field_m is not None:
            ox, oy = field_origin
            half = np.array(sport.field_m) / 2.0
            lo, hi = np.array([ox, oy]) - half - 3.0, np.array([ox, oy]) + half + 3.0
            if len(pts_a):  # the action may be off the field: include it
                lo, hi = (
                    np.minimum(lo, pts_a.min(axis=0) - 2.0),
                    np.maximum(hi, pts_a.max(axis=0) + 2.0),
                )
        elif len(pts_a):
            lo, hi = pts_a.min(axis=0) - 6.0, pts_a.max(axis=0) + 6.0
        else:
            lo, hi = np.array([-30.0, -20.0]), np.array([30.0, 20.0])
        w, h = size
        scale = min(w / (hi[0] - lo[0]), h / (hi[1] - lo[1]))
        centre = (lo + hi) / 2.0
        self._scale = scale
        self._centre = centre

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        w, h = self.size
        xy = np.asarray(xy, float)
        return np.stack(
            [
                w / 2.0 + (xy[..., 0] - self._centre[0]) * self._scale,
                h / 2.0 - (xy[..., 1] - self._centre[1]) * self._scale,
            ],
            axis=-1,
        )

    def render(self, t: float) -> np.ndarray:
        w, h = self.size
        img = np.empty((h, w, 3), np.uint8)
        img[:] = _bgr(self.sport.ground_rgb)
        ox, oy = self.origin
        for poly in self.sport.lines():
            pts = self.to_px(poly[:, :2] + np.array([ox, oy])).astype(np.int32)
            cv2.polylines(img, [pts], False, (225, 235, 225), 2, cv2.LINE_AA)
        snap = self.scene.sample(t)
        if self.scene.ball is not None and self.scene.ball.xyz is not None:
            times = t - np.linspace(self.trail_s, 0.0, 12)
            path = []
            for tp in times:
                b = self.scene.sample(float(tp)).ball
                path.append(b.xyz[:2] if b is not None and b.xyz is not None else [np.nan, np.nan])
            px = self.to_px(np.array(path))
            for i in range(len(px) - 1):
                if np.isfinite(px[[i, i + 1]]).all():
                    cv2.line(
                        img,
                        tuple(int(v) for v in px[i]),
                        tuple(int(v) for v in px[i + 1]),
                        _bgr(BALL_RGB),
                        2,
                        cv2.LINE_AA,
                    )
        r = max(5, int(self._scale * 0.9))
        for s in snap.people:
            if s.xyz is None:
                continue
            hips = s.xyz[[KP["left_hip"], KP["right_hip"]], :2]
            hips = hips[np.isfinite(hips).all(axis=1)]
            if not len(hips):
                continue
            c = self.to_px(hips.mean(axis=0))
            col = person_rgb(DrawPerson(s.id, s.xy, s.conf, s.bbox, s.team, s.colour))
            cv2.circle(img, (int(c[0]), int(c[1])), r, _bgr(col), -1, cv2.LINE_AA)
            cv2.circle(img, (int(c[0]), int(c[1])), r, (250, 250, 250), 1, cv2.LINE_AA)
            cv2.putText(
                img,
                str(s.id),
                (int(c[0]) - r, int(c[1]) - r - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                max(0.3, r / 18.0),
                (250, 250, 250),
                1,
                cv2.LINE_AA,
            )
        if snap.ball is not None and snap.ball.xyz is not None and np.isfinite(snap.ball.xyz).all():
            c = self.to_px(snap.ball.xyz[:2])
            cv2.circle(
                img,
                (int(c[0]), int(c[1])),
                max(3, r // 2),
                _bgr(self.sport.ball_rgb),
                -1,
                cv2.LINE_AA,
            )
            cv2.circle(img, (int(c[0]), int(c[1])), max(3, r // 2), (20, 20, 20), 1, cv2.LINE_AA)
        return img


# ----------------------------------------------------------------------------- all of them


def estimate_depth_range(view: View, scene: ReplayScene, times: np.ndarray) -> tuple[float, float]:
    """A fixed ``(near, far)`` in metres for a whole clip, from where the people are (5th / 95th percentile of
    their joints' depths at a few instants), so that players use the middle of the range and the ground in front
    and behind them the ends - and the picture does not pulse from frame to frame."""
    ds = []
    for t in np.linspace(times[0], times[-1], 5):
        fr = view.frame(scene, float(t))
        for p in fr.people:
            if p.depth is not None:
                ds.append(p.depth[np.isfinite(p.depth)])
    d = np.concatenate(ds) if ds else np.zeros(0)
    if not len(d):
        return 2.0, 120.0
    lo, hi = float(np.percentile(d, 5)), float(np.percentile(d, 95))
    near = max(1.0, 0.6 * lo)
    far = max(1.8 * hi, near * 2.5)
    return near, far


class Renderer:
    """All the control pictures of one clip: ``Renderer(...).render(t)`` -> ``{kind: BGR image}``."""

    def __init__(
        self,
        scene: ReplayScene,
        view: View,
        kinds: list[str] | tuple[str, ...],
        *,
        sport: Sport | None = None,
        times: np.ndarray | None = None,
        near: float | None = None,
        far: float | None = None,
        field_origin: tuple[float, float] = (0.0, 0.0),
        trail_s: float = 1.2,
        min_person_px: float = 20.0,
        lines: bool = True,
    ):
        unknown = [k for k in kinds if k not in CONTROL_KINDS]
        if unknown:
            raise RenderError(f"unknown control {unknown}; known: {', '.join(CONTROL_KINDS)}")
        self.scene, self.view, self.kinds = scene, view, list(kinds)
        self.last_frame: DrawFrame | None = None
        self.sport = sport or get_sport(scene.sport)
        self.field_origin, self.trail_s, self.min_person_px, self.lines = (
            field_origin,
            trail_s,
            min_person_px,
            lines,
        )
        self.near, self.far = near, far
        if "depth" in self.kinds:
            probe = view.frame(scene, float(scene.t_start))
            if probe.camera is None:
                raise RenderError(
                    "depth needs a 3D view (3D tracking with a calibrated or virtual camera)"
                )
            if near is None or far is None:
                n, f = estimate_depth_range(
                    view, scene, times if times is not None else scene.times
                )
                self.near, self.far = near or n, far or f
        self.topdown = (
            TopDownRenderer(scene, view.size, self.sport, field_origin, trail_s)
            if "topdown" in self.kinds
            else None
        )

    def render(self, t: float) -> dict[str, np.ndarray]:
        fr = self.view.frame(self.scene, t)
        self.last_frame = fr  # what was drawn: people and ball in output pixels
        out: dict[str, np.ndarray] = {}
        for k in self.kinds:
            if k == "pose":
                out[k] = render_pose(fr, min_person_px=self.min_person_px)
            elif k == "boxes":
                out[k] = render_boxes(fr, self.sport)
            elif k == "proxy":
                out[k] = render_proxy(fr, self.sport, self.field_origin, self.lines)
            elif k == "depth":
                out[k] = render_depth(fr, self.near or 2.0, self.far or 120.0)
            elif k == "trail":
                out[k] = render_trail(self.view, self.scene, t, fr, self.trail_s)
            elif k == "topdown":
                assert self.topdown is not None
                out[k] = self.topdown.render(t)
        return out


__all__ = [
    "CONTROL_KINDS",
    "DrawBall",
    "RenderError",
    "Renderer",
    "TopDownRenderer",
    "estimate_depth_range",
    "ground_depth",
    "id_rgb",
    "person_rgb",
    "render_boxes",
    "render_depth",
    "render_pose",
    "render_proxy",
    "render_trail",
]

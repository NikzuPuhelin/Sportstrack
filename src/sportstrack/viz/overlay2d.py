"""Stage 5: multi-view 2D debug overlays.

Each camera's video gets: detected 2D keypoints (small grey rings) and the *reprojected* 3D
skeleton / equipment in a per-Global-ID colour.  Reprojection is the real consistency check: if
the coloured skeleton does not sit on the athlete in every view, calibration, sync or association
is wrong.  Colours come from the Global ID, so an ID swap is immediately visible as a colour flip.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..calibration import CameraModel
from ..skeleton import COCO_EDGES, KP
from ..types import (
    CameraFrame,
    Equipment3D,
    EquipmentDetection2D,
    FrameResult,
    PersonDetection2D,
    Player3D,
)
from .palette import BALL_RGB, id_rgb, team_rgb

Color = tuple[int, int, int]


def _bgr(rgb: tuple[int, int, int]) -> Color:
    return rgb[2], rgb[1], rgb[0]


def id_color(identifier: int) -> Color:
    """Stable, well-separated BGR colour per integer ID (golden-ratio hue stepping)."""
    return _bgr(id_rgb(identifier))


def _project(cam: CameraModel, xyz: np.ndarray) -> np.ndarray:
    """Project (N, 3) world points; NaN rows / points behind the camera come back as NaN."""
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    out = np.full((len(xyz), 2), np.nan)
    ok = np.isfinite(xyz).all(axis=1)
    if ok.any():
        ok[ok] = cam.depth(xyz[ok]) > 0.05
    if ok.any():
        out[ok] = cam.project(xyz[ok])
    return out


def _pt(p: np.ndarray) -> tuple[int, int]:
    x, y = float(p[0]), float(p[1])
    return round(max(-1e5, min(1e5, x))), round(max(-1e5, min(1e5, y)))


_EDGES = np.array(COCO_EDGES)


def draw_skeleton(
    img: np.ndarray, pts: np.ndarray, color: Color, thickness: int = 2, joints: bool = True
) -> None:
    ok = np.isfinite(pts).all(axis=1)
    if not ok.any():
        return
    ip = np.rint(np.clip(np.where(ok[:, None], pts, 0.0), -1e5, 1e5)).astype(np.int32)
    keep = ok[_EDGES[:, 0]] & ok[_EDGES[:, 1]]
    if keep.any():  # all bones in one call
        cv2.polylines(img, list(ip[_EDGES[keep]]), False, color, thickness, cv2.LINE_AA)
    if joints:
        for x, y in ip[ok]:
            cv2.circle(img, (int(x), int(y)), thickness + 1, color, -1, cv2.LINE_AA)


_FONT = cv2.FONT_HERSHEY_DUPLEX


def _text(
    img: np.ndarray, text: str, org: tuple[int, int], scale: float, color: Color, thick: int = 1
) -> None:
    """Text with a dark outline, readable on grass, sky and jerseys alike."""
    cv2.putText(img, text, org, _FONT, scale, (20, 20, 20), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, _FONT, scale, color, thick, cv2.LINE_AA)


def _dashed_polyline(img: np.ndarray, pts: np.ndarray, color: Color, thickness: int) -> None:
    for i in range(0, len(pts), 2):  # every other segment
        a, b = pts[i], pts[(i + 1) % len(pts)]
        cv2.line(img, _pt(a), _pt(b), color, thickness, cv2.LINE_AA)


def _ground_ring(
    cam: CameraModel, xy: np.ndarray, radius: float, scale: float = 1.0, segments: int = 28
) -> np.ndarray | None:
    """A circle of ``radius`` metres on the ground around ``xy``, projected into the camera."""
    ang = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ring = np.stack(
        [xy[0] + radius * np.cos(ang), xy[1] + radius * np.sin(ang), np.zeros(segments)], 1
    )
    uv = _project(cam, ring) * scale
    return uv if np.isfinite(uv).all() else None


def _badge_box(anchor: tuple[int, int], text: str, scale: float, shape: tuple[int, ...]) -> dict:
    """Where a number tag sits: centred above ``anchor`` and kept inside the picture."""
    thick = 2 if scale >= 0.8 else 1
    (tw, th), base = cv2.getTextSize(text, _FONT, scale, thick)
    pad = max(3, round(5 * scale))
    w, h = tw + 2 * pad, th + base + pad
    x0 = int(np.clip(anchor[0] - w // 2, 0, max(0, shape[1] - w)))
    y1 = anchor[1] - max(4, round(7 * scale))
    return {
        "x0": x0, "y0": y1 - h, "w": w, "h": h, "pad": pad, "thick": thick, "base": base,
        "anchor": anchor, "scale": scale, "text": text, "moved": False,
    }  # fmt: skip


def _avoid(box: dict, placed: list[tuple[int, int, int, int]], width: int = 10**9) -> None:
    """Move a tag to the nearest free spot - lifted above the ones already placed, or, when the
    top of the picture is reached, shifted sideways - so numbers in a scrum stay readable."""

    def rect(dx: int, dy: int) -> tuple[int, int, int, int]:
        x0 = int(np.clip(box["x0"] + dx, 0, max(0, width - box["w"])))
        return x0, box["y0"] + dy, x0 + box["w"], box["y0"] + dy + box["h"]

    def free(r: tuple[int, int, int, int]) -> bool:
        return not any(
            r[0] < q[2] + 2 and q[0] < r[2] + 2 and r[1] < q[3] + 2 and q[1] < r[3] + 2
            for q in placed
        )

    step = box["h"] + 3
    candidates = [(0, -k * step) for k in range(9) if box["y0"] - k * step >= 0]
    candidates += [(sgn * j * (box["w"] + 3), 0) for j in range(1, 5) for sgn in (1, -1)]
    chosen = next((c for c in candidates if free(rect(*c))), (0, 0))
    r = rect(*chosen)
    box["moved"] = chosen != (0, 0)
    box["x0"], box["y0"] = r[0], r[1]
    placed.append(r)


def _draw_badge(img: np.ndarray, box: dict, fill: Color, hidden: bool) -> None:
    x0, y0, w, h, pad = box["x0"], box["y0"], box["w"], box["h"], box["pad"]
    x1, y1 = x0 + w, y0 + h
    ax, ay = box["anchor"]
    rect = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    if box["moved"]:  # a stalk down to the head the number belongs to
        cv2.line(img, (min(max(ax, x0), x1), y1), (ax, ay), fill, 2, cv2.LINE_AA)
        shapes = [rect]
    else:
        tail = np.array(
            [[ax - pad, y1], [ax + pad, y1], [ax, y1 + max(5, round(8 * box["scale"]))]]
        )
        shapes = [rect, tail]
    if hidden:  # see-through: blend inside the tag's own rectangle only (a whole-frame copy per
        ry0, ry1 = max(0, y0), min(img.shape[0], y1 + 12)  # tag would cost more than the tracking)
        rx0, rx1 = max(0, x0), min(img.shape[1], x1 + 1)
        if ry1 > ry0 and rx1 > rx0:
            roi = img[ry0:ry1, rx0:rx1]
            layer = roi.copy()
            cv2.fillPoly(layer, [s - [rx0, ry0] for s in shapes], fill, cv2.LINE_AA)
            cv2.addWeighted(layer, 0.55, roi, 0.45, 0, dst=roi)
        _dashed_polyline(img, rect.astype(float), (255, 255, 255), 1)
    else:
        cv2.fillPoly(img, shapes, fill, cv2.LINE_AA)
        cv2.polylines(img, [rect], True, (255, 255, 255), 1, cv2.LINE_AA)
    org = (x0 + pad, y1 - box["base"] // 2 - pad // 2)
    cv2.putText(
        img, box["text"], org, _FONT, box["scale"], (255, 255, 255), box["thick"], cv2.LINE_AA
    )


def _draw_ghost(img: np.ndarray, pts: np.ndarray, color: Color) -> None:
    """A thin, half-transparent skeleton for a player nobody can see right now."""
    ok = np.isfinite(pts).all(axis=1)
    if not ok.any():
        return
    x0, y0 = np.floor(pts[ok].min(axis=0)).astype(int) - 6
    x1, y1 = np.ceil(pts[ok].max(axis=0)).astype(int) + 6
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(img.shape[1], x1), min(img.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    layer = roi.copy()
    draw_skeleton(layer, pts - [x0, y0], color, 1)
    cv2.addWeighted(layer, 0.5, roi, 0.5, 0, dst=roi)


def render_overlay(
    image: np.ndarray,
    cam: CameraModel,
    players: Sequence[Player3D],
    equipment: Sequence[Equipment3D],
    people_2d: Sequence[PersonDetection2D] = (),
    timestamp: float | None = None,
    *,
    badges: bool = True,
    out_width: int | None = None,
) -> np.ndarray:
    """The tracking drawn over one camera's picture (shrunk to ``out_width`` pixels if given -
    a live mosaic never shows the full resolution, so it is cheaper to draw it small).

    With ``badges`` (the default) every player gets a large ID number tag in their team colour
    above the head and a team-coloured ring on the ground; players nobody can see right now
    (``predicted``) are drawn ghosted with a dashed ring, and equipment gets a tag that says
    whose hands it is believed to be in while it is hidden.
    """
    k = 1.0
    if out_width is not None and 0 < out_width < image.shape[1]:
        k = out_width / image.shape[1]
        out = cv2.resize(
            image, (out_width, max(1, round(image.shape[0] * k))), interpolation=cv2.INTER_AREA
        )
    else:
        out = image.copy()
    for det in people_2d:  # raw detections, for comparison with the reprojection
        for x, y, c in det.keypoints:
            if c > 0 and np.isfinite(x) and np.isfinite(y):
                cv2.circle(
                    out,
                    _pt(np.array([x, y]) * k),
                    3 if k < 1 else 4,
                    (200, 200, 200),
                    1,
                    cv2.LINE_AA,
                )

    def depth_of(p: Player3D) -> float:
        root = p.root
        return float(cam.depth(root[None])[0]) if root is not None else 0.0

    ordered = sorted(players, key=depth_of)  # near first: they get the best spot for their tag
    tags: dict[int, dict] = {}
    placed: list[tuple[int, int, int, int]] = []
    projected = {p.global_id: _project(cam, p.keypoints) * k for p in ordered}
    if badges:
        for p in ordered:
            pts = projected[p.global_id]
            finite = np.isfinite(pts).all(axis=1)
            if not finite.any():
                continue
            top, bottom = pts[finite][:, 1].min(), pts[finite][:, 1].max()
            scale = float(np.clip((bottom - top) / 95.0, 0.6, 1.7))
            torso = [
                i for i in (KP["left_shoulder"], KP["right_shoulder"], KP["nose"]) if finite[i]
            ]
            cx = float(pts[torso][:, 0].mean()) if torso else float(pts[finite][:, 0].mean())
            box = _badge_box((round(cx), round(top)), str(p.global_id), scale, out.shape)
            _avoid(box, placed, out.shape[1])
            tags[p.global_id] = box

    for p in reversed(ordered):  # far first: near players end up on top
        color = id_color(p.global_id)
        team_bgr = _bgr(team_rgb(p.team, p.global_id))
        pts = projected[p.global_id]
        finite = np.isfinite(pts).all(axis=1)
        ghost = bool(p.predicted)
        if ghost:
            _draw_ghost(out, pts, color)
        else:
            tall = np.isfinite(pts).any() and np.nanmax(pts[:, 1]) - np.nanmin(pts[:, 1]) > 80
            draw_skeleton(
                out, pts, color, 3 if badges and (tall or k == 1.0) else 2, joints=tall or k == 1.0
            )
        if not badges:
            anchor = next(
                (
                    pts[i]
                    for i in (KP["nose"], KP["left_shoulder"], KP["right_shoulder"])
                    if finite[i]
                ),
                None,
            )
            if anchor is not None:
                speed = p.root_speed_mps
                label = f"ID {p.global_id}" + (f"  {speed:.1f} m/s" if np.isfinite(speed) else "")
                x, y = _pt(anchor)
                cv2.putText(
                    out,
                    label,
                    (x - 20, y - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            continue
        box = tags.get(p.global_id)
        if box is None:
            continue
        root = p.root
        if root is not None and np.isfinite(root).all():
            ring = _ground_ring(cam, root[:2], 0.5, k)
            if ring is not None:
                if ghost:
                    _dashed_polyline(out, ring, team_bgr, 2)
                else:
                    cv2.polylines(
                        out, [np.round(ring).astype(np.int32)], True, team_bgr, 3, cv2.LINE_AA
                    )
        _draw_badge(out, box, team_bgr, ghost)
        speed = p.root_speed_mps
        bottom = pts[finite][:, 1].max()
        if (bottom - pts[finite][:, 1].min()) > 70 and np.isfinite(speed) and not ghost:
            sc = box["scale"]
            _text(
                out,
                f"{speed:.1f} m/s",
                (box["anchor"][0] - round(28 * sc), round(bottom) + round(18 * sc)),
                0.4 * sc + 0.15,
                (255, 255, 255),
            )

    ball_bgr = _bgr(BALL_RGB)
    for e in equipment:
        uv = _project(cam, e.position)[0] * k
        if not np.isfinite(uv).all():
            continue
        if not badges:
            color = id_color(1000 + e.track_id)
            cv2.circle(out, _pt(uv), 9, color, 2 if e.observed else 1, cv2.LINE_AA)
            tag = f"{e.label} {e.speed_mps:.1f} m/s" + ("" if e.observed else " (pred)")
            cv2.putText(
                out,
                tag,
                (_pt(uv)[0] + 12, _pt(uv)[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
            continue
        x, y = _pt(uv)
        if e.observed:
            cv2.circle(out, (x, y), 11, (20, 20, 20), 4, cv2.LINE_AA)
            cv2.circle(out, (x, y), 11, ball_bgr, 2, cv2.LINE_AA)
        else:
            ring = np.stack(
                [
                    x + 11 * np.cos(np.linspace(0, 2 * np.pi, 16, endpoint=False)),
                    y + 11 * np.sin(np.linspace(0, 2 * np.pi, 16, endpoint=False)),
                ],
                1,
            )
            _dashed_polyline(out, ring, ball_bgr, 2)
        name = "BALL" if "ball" in e.label else e.label.upper()
        tag = f"{name} {e.track_id}"
        if not e.observed:
            tag += f"  with #{e.held_by}" if e.held_by is not None else "  (predicted)"
        _text(out, tag, (x + 15, y - 8), 0.5, ball_bgr, 1)

    if timestamp is not None:
        _text(out, f"{cam.camera_id}  t={timestamp:7.3f}s", (8, 20), 0.5, (255, 255, 255))
    return out


def render_overlay_2d(
    image: np.ndarray,
    camera_id: str,
    people: Sequence[PersonDetection2D],
    equipment: Sequence[EquipmentDetection2D] = (),
    timestamp: float | None = None,
    *,
    badges: bool = True,
    balls: Sequence[Any] = (),
    ball_trail: Sequence[tuple[float, float]] = (),
    ball_label: str = "BALL",
) -> np.ndarray:
    """Tracking drawn straight from one camera's 2D detections (no calibration needed).

    Colours come from the camera-local tracker ID, so a person keeps their colour while the
    tracker follows them in that view.  With ``badges`` every person gets a large ID number tag
    above the box (stacked where boxes crowd together); ``balls`` are tracked ball states (anything
    with ``center``, ``observed``, ``primary``, ``track_id``, ``bbox_xyxy``) and ``ball_trail`` the
    recent centres of the primary ball; ``ball_label`` is what the tracked ball is called.
    """
    out = image.copy()
    ordered = sorted(people, key=lambda d: -float(d.bbox_xyxy[3]))  # nearest (lowest) first
    tags: dict[int, dict] = {}
    if badges:
        placed: list[tuple[int, int, int, int]] = []
        for k, det in enumerate(ordered):
            h = float(det.bbox_xyxy[3] - det.bbox_xyxy[1])
            scale = float(np.clip(h / 95.0, 0.55, 1.5))
            anchor = (
                round(float((det.bbox_xyxy[0] + det.bbox_xyxy[2]) / 2)),
                round(float(det.bbox_xyxy[1])),
            )
            box = _badge_box(
                anchor,
                str(det.local_track_id) if det.local_track_id >= 0 else "?",
                scale,
                out.shape,
            )
            _avoid(box, placed, out.shape[1])
            tags[k] = box
    for k, det in reversed(list(enumerate(ordered))):  # far first: near players end up on top
        color = id_color(det.local_track_id if det.local_track_id >= 0 else 0)
        pts = np.where((det.keypoints[:, 2:3] > 0), det.keypoints[:, :2], np.nan)
        draw_skeleton(out, pts, color, 2, joints=False)
        x1, y1, x2, y2 = _pt(det.bbox_xyxy[:2]) + _pt(det.bbox_xyxy[2:])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        if badges:
            _draw_badge(out, tags[k], color, False)
        else:
            tag = f"T{det.local_track_id}" if det.local_track_id >= 0 else "T?"
            cv2.putText(
                out, f"{tag} {det.score:.2f}", (x1, max(12, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
            )  # fmt: skip
    for e in equipment:  # raw ball detections: thin boxes with their score
        x1, y1, x2, y2 = _pt(e.bbox_xyxy[:2]) + _pt(e.bbox_xyxy[2:])
        color = (0, 200, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        cv2.putText(
            out, f"{e.score:.2f}", (x2 + 2, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA
        )  # fmt: skip
    ball_bgr = _bgr(BALL_RGB)
    if len(ball_trail) > 1:
        cv2.polylines(
            out,
            [np.round(np.asarray(ball_trail, float)).astype(np.int32)],
            False,
            ball_bgr,
            2,
            cv2.LINE_AA,
        )
    for b in balls:
        cx, cy = _pt(np.asarray(b.center, float))
        r = max(9, round(float(np.max(np.asarray(b.bbox_xyxy[2:]) - np.asarray(b.bbox_xyxy[:2])))))
        if b.observed:
            cv2.circle(out, (cx, cy), r + 2, (20, 20, 20), 4, cv2.LINE_AA)
            cv2.circle(out, (cx, cy), r + 2, ball_bgr, 2, cv2.LINE_AA)
        else:
            ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            ring = np.stack([cx + (r + 2) * np.cos(ang), cy + (r + 2) * np.sin(ang)], 1)
            _dashed_polyline(out, ring, ball_bgr, 2)
        if b.primary:
            _text(
                out,
                f"{ball_label}{'' if b.observed else ' (predicted)'}",
                (cx + r + 6, cy - r),
                0.55,
                ball_bgr,
                1,
            )
    if timestamp is not None:
        _text(out, f"{camera_id}  t={timestamp:7.3f}s", (8, 20), 0.5, (255, 255, 255))
    return out


class OverlayWriter:
    """Writes one ``overlay_<camera>.mp4`` per camera."""

    def __init__(self, out_dir: str | Path, cameras: Mapping[str, CameraModel], fps: float):
        self.out_dir = Path(out_dir)
        self.cameras = dict(cameras)
        self.fps = fps
        self._writers: dict[str, cv2.VideoWriter] = {}

    def _writer(self, cam_id: str, shape: tuple[int, ...]) -> cv2.VideoWriter:
        if cam_id not in self._writers:
            h, w = shape[:2]
            path = self.out_dir / f"overlay_{cam_id}.mp4"
            vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            if not vw.isOpened():
                raise RuntimeError(f"cannot write {path}: OpenCV has no usable mp4v encoder")
            self._writers[cam_id] = vw
        return self._writers[cam_id]

    def write(
        self,
        frames: Mapping[str, CameraFrame],
        result: FrameResult,
        people_by_cam: Mapping[str, Sequence[PersonDetection2D]],
    ) -> None:
        for cam_id, frame in frames.items():
            img = render_overlay(
                frame.image, self.cameras[cam_id], result.players, result.equipment,
                people_by_cam.get(cam_id, ()), result.timestamp,
            )  # fmt: skip
            self._writer(cam_id, img.shape).write(img)

    def close(self) -> None:
        for w in self._writers.values():
            w.release()
        self._writers.clear()

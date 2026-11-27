"""Stage 5: multi-view 2D debug overlays.

Each camera's video gets: detected 2D keypoints (small grey rings) and the *reprojected* 3D
skeleton / equipment in a per-Global-ID colour.  Reprojection is the real consistency check: if
the coloured skeleton does not sit on the athlete in every view, calibration, sync or association
is wrong.  Colours come from the Global ID, so an ID swap is immediately visible as a colour flip.
"""

from __future__ import annotations

import colorsys
from collections.abc import Mapping, Sequence
from pathlib import Path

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

Color = tuple[int, int, int]


def id_color(identifier: int) -> Color:
    """Stable, well-separated BGR colour per integer ID (golden-ratio hue stepping)."""
    r, g, b = colorsys.hsv_to_rgb((identifier * 0.61803398875) % 1.0, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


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
    p = np.clip(p, -1e5, 1e5)
    return round(p[0]), round(p[1])


def draw_skeleton(img: np.ndarray, pts: np.ndarray, color: Color, thickness: int = 2) -> None:
    for a, b in COCO_EDGES:
        if np.isfinite(pts[a]).all() and np.isfinite(pts[b]).all():
            cv2.line(img, _pt(pts[a]), _pt(pts[b]), color, thickness, cv2.LINE_AA)
    for p in pts:
        if np.isfinite(p).all():
            cv2.circle(img, _pt(p), thickness + 1, color, -1, cv2.LINE_AA)


def render_overlay(
    image: np.ndarray,
    cam: CameraModel,
    players: Sequence[Player3D],
    equipment: Sequence[Equipment3D],
    people_2d: Sequence[PersonDetection2D] = (),
    timestamp: float | None = None,
) -> np.ndarray:
    out = image.copy()
    for det in people_2d:  # raw detections, for comparison with the reprojection
        for x, y, c in det.keypoints:
            if c > 0 and np.isfinite(x) and np.isfinite(y):
                cv2.circle(out, _pt(np.array([x, y])), 4, (200, 200, 200), 1, cv2.LINE_AA)

    for p in players:
        color = id_color(p.global_id)
        pts = _project(cam, p.keypoints)
        draw_skeleton(out, pts, color)
        anchor = next(
            (
                pts[i]
                for i in (KP["nose"], KP["left_shoulder"], KP["right_shoulder"])
                if np.isfinite(pts[i]).all()
            ),
            None,
        )
        if anchor is not None:
            speed = p.root_speed_mps
            label = f"ID {p.global_id}" + (f"  {speed:.1f} m/s" if np.isfinite(speed) else "")
            x, y = _pt(anchor)
            cv2.putText(
                out, label, (x - 20, y - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA
            )

    for e in equipment:
        uv = _project(cam, e.position)[0]
        if np.isfinite(uv).all():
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

    if timestamp is not None:
        cv2.putText(
            out,
            f"{cam.camera_id}  t={timestamp:7.3f}s",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return out


def render_overlay_2d(
    image: np.ndarray,
    camera_id: str,
    people: Sequence[PersonDetection2D],
    equipment: Sequence[EquipmentDetection2D] = (),
    timestamp: float | None = None,
) -> np.ndarray:
    """Tracking drawn straight from one camera's 2D detections (no calibration needed).

    Colours come from the camera-local tracker ID, so a person keeps their colour while the
    tracker follows them in that view.
    """
    out = image.copy()
    for det in people:
        color = id_color(det.local_track_id if det.local_track_id >= 0 else 0)
        pts = np.where((det.keypoints[:, 2:3] > 0), det.keypoints[:, :2], np.nan)
        draw_skeleton(out, pts, color)
        x1, y1, x2, y2 = _pt(det.bbox_xyxy[:2]) + _pt(det.bbox_xyxy[2:])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        tag = f"T{det.local_track_id}" if det.local_track_id >= 0 else "T?"
        cv2.putText(
            out, f"{tag} {det.score:.2f}", (x1, max(12, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )  # fmt: skip
    for e in equipment:
        x1, y1, x2, y2 = _pt(e.bbox_xyxy[:2]) + _pt(e.bbox_xyxy[2:])
        color = (0, 200, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        cv2.putText(
            out, f"{e.label} {e.score:.2f}", (x1, max(12, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
        )  # fmt: skip
    if timestamp is not None:
        cv2.putText(
            out, f"{camera_id}  t={timestamp:7.3f}s", (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )  # fmt: skip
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

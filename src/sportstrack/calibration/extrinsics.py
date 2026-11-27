"""Stage 2b: extrinsic calibration into one shared metric world frame.

Spec: "solves perspective-n-point transformations (cv2.solvePnP) using 6+ known 3D
field/court landmarks to map all camera positions into a single shared metric 3D
world coordinate system."

Workflow: survey landmarks once (``field_landmarks.json``: name -> [X, Y, Z] metres),
click/detect the same landmarks in each camera's reference frame (``cam1_pixels.json``:
name -> [u, v]), then call :func:`solve_extrinsics` per camera.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .camera import CameraModel, Intrinsics


class CalibrationError(RuntimeError):
    pass


@dataclass
class ExtrinsicsReport:
    camera_id: str
    names: list[str]
    rmse_px: float
    per_point_px: np.ndarray

    def worst(self) -> tuple[str, float]:
        i = int(np.argmax(self.per_point_px))
        return self.names[i], float(self.per_point_px[i])


def load_points_json(path: str | Path) -> dict[str, list[float]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def match_landmarks(
    world: Mapping[str, Sequence[float]], pixels: Mapping[str, Sequence[float]]
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Pair surveyed 3D landmarks with their 2D observations by name."""
    names = sorted(set(world) & set(pixels))
    xyz = np.array([world[n] for n in names], dtype=float).reshape(-1, 3)
    uv = np.array([pixels[n] for n in names], dtype=float).reshape(-1, 2)
    return names, xyz, uv


def solve_extrinsics(
    camera_id: str,
    intr: Intrinsics,
    world_pts: np.ndarray,
    pixel_pts: np.ndarray,
    names: Sequence[str] | None = None,
    min_points: int = 6,
) -> tuple[CameraModel, ExtrinsicsReport]:
    """Estimate R, t from 2D-3D landmark correspondences with ``cv2.solvePnP`` (+ LM refinement).

    Coplanar landmarks (e.g. only court lines on Z=0) are accepted, but adding a few
    off-plane points (net posts, goal posts) noticeably improves depth accuracy.
    """
    obj = np.asarray(world_pts, dtype=np.float64).reshape(-1, 3)
    img = np.asarray(pixel_pts, dtype=np.float64).reshape(-1, 2)
    if len(obj) != len(img):
        raise CalibrationError("world and pixel landmark counts differ")
    if len(obj) < min_points:
        raise CalibrationError(f"{camera_id}: need at least {min_points} landmarks, got {len(obj)}")

    ok, rvec, tvec = cv2.solvePnP(obj, img, intr.K, intr.dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise CalibrationError(f"{camera_id}: solvePnP failed")
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, intr.K, intr.dist, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    cam = CameraModel.from_intrinsics(camera_id, intr, R, tvec.reshape(3))

    err = np.linalg.norm(cam.project(obj) - img, axis=1)
    report = ExtrinsicsReport(
        camera_id=camera_id,
        names=list(names) if names is not None else [str(i) for i in range(len(obj))],
        rmse_px=float(np.sqrt(np.mean(err**2))),
        per_point_px=err,
    )
    return cam, report

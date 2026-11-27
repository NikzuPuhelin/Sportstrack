"""Stage 4: epipolar / ray-geometry costs for cross-camera association.

Two detections of the same physical point seen from two cameras produce two viewing rays that
(nearly) intersect in 3D.  The shortest distance between the rays is therefore a metric-scale,
resolution-independent matching cost; the spec's gate is 0.5 m.
"""

from __future__ import annotations

import numpy as np

from ..calibration import CameraModel


def ray_ray_distance(o1: np.ndarray, d1: np.ndarray, o2: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """Shortest distance between the infinite lines (o1 + s*d1) and (o2 + u*d2).

    Broadcasts over leading dimensions; near-parallel lines fall back to point-to-line distance.
    """
    o1, d1, o2, d2 = (np.asarray(a, dtype=float) for a in (o1, d1, o2, d2))
    n = np.cross(d1, d2)
    n_norm = np.linalg.norm(n, axis=-1)
    w = o2 - o1
    skew = np.abs(np.sum(w * n, axis=-1)) / np.maximum(n_norm, 1e-12)
    parallel = np.linalg.norm(np.cross(w, d1), axis=-1) / np.maximum(
        np.linalg.norm(d1, axis=-1), 1e-12
    )
    return np.where(n_norm < 1e-9, parallel, skew)


def keypoint_ray_cost(
    cam_a: CameraModel,
    kps_a: np.ndarray,
    cam_b: CameraModel,
    kps_b: np.ndarray,
    conf_min: float = 0.5,
    min_common: int = 4,
) -> float:
    """Median ray-to-ray distance (m) over keypoints confidently seen in both views.

    The median (not mean) keeps one mislocated keypoint from vetoing a correct match.
    Returns ``inf`` when fewer than ``min_common`` keypoints are shared.
    """
    a = np.asarray(kps_a, dtype=float)
    b = np.asarray(kps_b, dtype=float)
    common = (
        (a[:, 2] >= conf_min) & (b[:, 2] >= conf_min)
        & np.isfinite(a[:, :2]).all(axis=1) & np.isfinite(b[:, :2]).all(axis=1)
    )  # fmt: skip
    if int(common.sum()) < min_common:
        return float("inf")
    oa, da = cam_a.rays(a[common, :2])
    ob, db = cam_b.rays(b[common, :2])
    return float(np.median(ray_ray_distance(oa, da, ob, db)))


def point_ray_cost(
    cam_a: CameraModel, uv_a: np.ndarray, cam_b: CameraModel, uv_b: np.ndarray
) -> float:
    """Ray-to-ray distance (m) for a single point (equipment centre) seen in two views."""
    oa, da = cam_a.rays(np.asarray(uv_a, dtype=float).reshape(1, 2))
    ob, db = cam_b.rays(np.asarray(uv_b, dtype=float).reshape(1, 2))
    return float(ray_ray_distance(oa, da[0], ob, db[0]))

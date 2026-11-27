"""Stage 4: confidence-weighted multi-view DLT triangulation.

``cv2.triangulatePoints`` (spec) handles exactly two views and takes no weights, so the
production path is a small weighted Direct Linear Transform that accepts any number of views
and per-view confidences.  :func:`triangulate_two_view_cv2` wraps the OpenCV call and is used
as a cross-check in the tests.

Numerics: the DLT is solved in *normalised* image coordinates (undistorted, K removed), where the
projection matrix is simply [R | t]; this keeps the SVD well-conditioned.  Per-view weights are
``confidence * focal_length`` so cameras with longer lenses (more pixels per ray angle) count more.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import cv2
import numpy as np

from ..calibration import CameraModel


class TriangulationResult(NamedTuple):
    xyz: np.ndarray  # (N, 3) NaN where fewer than ``min_views`` usable views
    n_views: np.ndarray  # (N,) int views that contributed to each point
    reproj_px: np.ndarray  # (N,) mean reprojection error in pixels (NaN if not triangulated)


def _dlt(norm_xy: np.ndarray, Rt: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted DLT for one point. norm_xy (V,2), Rt (V,3,4), w (V,). Returns (3,) or NaN."""
    rows = []
    for (x, y), P, wi in zip(norm_xy, Rt, w, strict=True):
        rows.append(wi * (x * P[2] - P[0]))
        rows.append(wi * (y * P[2] - P[1]))
    _, _, vt = np.linalg.svd(np.asarray(rows))
    X = vt[-1]
    if abs(X[3]) < 1e-12:
        return np.full(3, np.nan)
    return X[:3] / X[3]


def triangulate_points(
    cams: Sequence[CameraModel],
    pts_px: np.ndarray,
    conf: np.ndarray,
    min_views: int = 2,
    outlier_px: float | None = 8.0,
) -> TriangulationResult:
    """Triangulate N points observed in V cameras.

    Args:
        cams:   V camera models.
        pts_px: (V, N, 2) *distorted* pixel observations; NaN allowed for missing ones.
        conf:   (V, N) per-observation confidence; <= 0 means "not observed".
        min_views: minimum number of views required per point.
        outlier_px: with >= 3 views, repeatedly drop the worst view while its reprojection error
            exceeds this (guards against a single mis-associated detection).  ``None`` disables.
    """
    pts_px = np.asarray(pts_px, dtype=float)
    conf = np.asarray(conf, dtype=float)
    V, N = pts_px.shape[:2]
    if len(cams) != V or conf.shape != (V, N):
        raise ValueError("cams, pts_px and conf disagree on shape")

    valid = np.isfinite(pts_px).all(axis=2) & (conf > 0)
    safe = np.where(np.isfinite(pts_px), pts_px, 0.0)
    norm = np.stack([cams[v].normalize(safe[v]) for v in range(V)])  # (V, N, 2)
    Rt = np.stack([np.hstack([c.R, c.t.reshape(3, 1)]) for c in cams])  # (V, 3, 4)
    focal = np.array([c.focal for c in cams])

    xyz = np.full((N, 3), np.nan)
    n_used = np.zeros(N, dtype=int)
    err = np.full(N, np.nan)

    floor = max(min_views, 2)

    def solve(j: int, views: np.ndarray):
        """DLT on ``views``; returns (X, per-view reprojection error px) or None if invalid."""
        X = _dlt(norm[views, j], Rt[views], conf[views, j] * focal[views])
        if not np.isfinite(X).all():
            return None
        cam_pts = np.einsum("vij,j->vi", Rt[views, :, :3], X) + Rt[views, :, 3]
        if (cam_pts[:, 2] <= 0).any():  # behind a camera: geometrically impossible
            return None
        proj = cam_pts[:, :2] / cam_pts[:, 2:3]
        return X, np.linalg.norm(proj - norm[views, j], axis=1) * focal[views]

    def refine(j: int, views: np.ndarray):
        """Per-point path with leave-one-out outlier rejection; returns (X, views, errors) or None."""
        sol = solve(j, views)
        # Leave-one-out outlier rejection.  The algebraic DLT spreads one bad view's error over
        # all views, so the worst-reprojected view is not necessarily the bad one; instead try
        # removing each view and keep the subset that fits best.
        while (
            sol is not None
            and outlier_px is not None
            and len(views) > floor
            and sol[1].max() > outlier_px
        ):
            candidates = []
            for k in range(len(views)):
                subset = np.delete(views, k)
                s = solve(j, subset)
                if s is not None:
                    candidates.append((s[1].max(), subset, s))
            if not candidates:
                break
            best_max, best_views, best_sol = min(candidates, key=lambda c: c[0])
            if best_max > 0.8 * sol[1].max():  # no view is clearly to blame: keep them all
                break
            views, sol = best_views, best_sol
        return None if sol is None else (sol[0], views, sol[1])

    # Fast path: one batched DLT for every point with all of its views.  Only points whose fit
    # is poor (and could therefore hide an outlier view) go through the per-point refinement.
    n_valid = valid.sum(axis=0)
    todo = np.flatnonzero(n_valid >= floor)
    if len(todo):
        w = np.where(valid, conf, 0.0) * focal[:, None]  # (V, N); 0 drops a view from the solve
        x, y = norm[..., 0], norm[..., 1]
        row_x = w[..., None] * (x[..., None] * Rt[:, None, 2, :] - Rt[:, None, 0, :])  # (V, N, 4)
        row_y = w[..., None] * (y[..., None] * Rt[:, None, 2, :] - Rt[:, None, 1, :])
        A = np.concatenate([row_x, row_y], axis=0).transpose(1, 0, 2)[todo]  # (n, 2V, 4)
        X4 = np.linalg.svd(A, full_matrices=False)[2][:, -1, :]  # (n, 4)
        good = np.abs(X4[:, 3]) >= 1e-12
        X = np.full((len(todo), 3), np.nan)
        X[good] = X4[good, :3] / X4[good, 3:4]
        cam_pts = np.einsum("vij,nj->vni", Rt[:, :, :3], np.nan_to_num(X)) + Rt[:, None, :, 3]
        v_ok = valid[:, todo]
        behind = ((cam_pts[..., 2] <= 0) & v_ok).any(axis=0)
        proj = cam_pts[..., :2] / np.where(cam_pts[..., 2:3] == 0, 1.0, cam_pts[..., 2:3])
        e = np.linalg.norm(proj - norm[:, todo], axis=2) * focal[:, None]  # (V, n)
        e = np.where(v_ok, e, 0.0)
        max_e = e.max(axis=0)
        nv = n_valid[todo]
        accept = good & ~behind
        suspect = accept & (nv > floor) & (max_e > outlier_px if outlier_px is not None else False)
        for k in np.flatnonzero(accept & ~suspect):
            j = todo[k]
            xyz[j], n_used[j], err[j] = X[k], nv[k], float(e[:, k].sum() / nv[k])
        for k in np.flatnonzero(suspect):
            j = todo[k]
            res = refine(j, np.flatnonzero(valid[:, j]))
            if res is not None:
                xyz[j], n_used[j], err[j] = res[0], len(res[1]), float(res[2].mean())
    return TriangulationResult(xyz, n_used, err)


def triangulate_two_view_cv2(
    cam_a: CameraModel, cam_b: CameraModel, pts_a: np.ndarray, pts_b: np.ndarray
) -> np.ndarray:
    """Reference two-view triangulation through ``cv2.triangulatePoints``. Inputs (N, 2) pixels."""
    ua = cam_a.undistort_px(pts_a).T.astype(np.float64)
    ub = cam_b.undistort_px(pts_b).T.astype(np.float64)
    X4 = cv2.triangulatePoints(cam_a.P, cam_b.P, ua, ub)
    return (X4[:3] / X4[3]).T

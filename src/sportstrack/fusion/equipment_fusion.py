"""Stage 4: fuse per-camera equipment detections into 3D observations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ..calibration import CameraModel
from ..config import FusionConfig
from ..types import EquipmentDetection2D, EquipmentObservation3D
from .association import progressive_associate
from .epipolar import point_ray_cost
from .triangulation import triangulate_points


class EquipmentFuser:
    """Associates same-label detections across cameras by ray distance, then triangulates.

    The detection box centre is used as the 3D point - accurate for balls, an approximation for
    elongated gear.  Axis-aligned boxes do not say which diagonal the implement lies along, so
    orientation (rackets / sticks / clubs) needs a keypoint-style detector behind the same
    ``EquipmentDetector`` protocol; see the README's "Known limitations".

    Every observation carries the covariance its camera geometry implies (see
    :meth:`covariance`), so the tracker smooths hard along the poorly observed depth direction
    of a distant ball and trusts a well-triangulated one.
    """

    def __init__(self, cfg: FusionConfig, cameras: Mapping[str, CameraModel]):
        self.cfg = cfg
        self.cameras = dict(cameras)

    def _pair_cost(
        self, cam_a: str, a: EquipmentDetection2D, cam_b: str, b: EquipmentDetection2D
    ) -> float:
        d = point_ray_cost(self.cameras[cam_a], a.center, self.cameras[cam_b], b.center)
        return (
            d / self.cfg.equipment_epipolar_max_dist_m
            if d <= self.cfg.equipment_epipolar_max_dist_m
            else float("inf")
        )

    def covariance(self, cam_ids: Sequence[str], point: np.ndarray, px_noise: float) -> np.ndarray:
        """Position covariance (m^2) of ``point`` seen from ``cam_ids`` with ``px_noise`` pixel noise.

        A camera pins the point well *across* its ray (``px_noise * distance / focal`` metres) and
        not at all *along* it; the information of all cameras adds up.
        """
        info = np.zeros((3, 3))
        for cid in cam_ids:
            cam = self.cameras[cid]
            v = point - cam.center
            d = float(np.linalg.norm(v))
            if d < 1e-6:
                continue
            r = v / d
            sigma = px_noise * d / float(cam.K[0, 0])
            info += (np.eye(3) - np.outer(r, r)) / sigma**2
        info += np.eye(3) * 1e-4  # a floor: nothing is known to better than ~100 m
        return np.linalg.inv(info)

    def fuse(
        self, dets_by_cam: Mapping[str, Sequence[EquipmentDetection2D]]
    ) -> list[EquipmentObservation3D]:
        labels = sorted({d.label for dets in dets_by_cam.values() for d in dets})
        out: list[EquipmentObservation3D] = []
        for label in labels:
            per_cam = {c: [d for d in dets if d.label == label] for c, dets in dets_by_cam.items()}
            for cluster in progressive_associate(per_cam, self._pair_cost):
                if len(cluster) < self.cfg.min_views:
                    continue
                cams = [self.cameras[c] for c in cluster]
                pts = np.stack([d.center for d in cluster.values()])[:, None, :]  # (V, 1, 2)
                conf = np.array([[d.score] for d in cluster.values()])  # (V, 1)
                tri = triangulate_points(
                    cams,
                    pts,
                    conf,
                    min_views=self.cfg.min_views,
                    outlier_px=self.cfg.reproj_outlier_px,
                )
                if np.isfinite(tri.xyz[0]).all():
                    reproj = float(tri.reproj_px[0])
                    px = max(self.cfg.equipment_pixel_noise_px, reproj)
                    out.append(
                        EquipmentObservation3D(
                            label=label,
                            position=tri.xyz[0],
                            n_views=int(tri.n_views[0]),
                            score=float(conf.mean()),
                            reproj_error_px=reproj,
                            cov=self.covariance(list(cluster), tri.xyz[0], px),
                        )
                    )
        return out

"""Stage 4: fuse per-camera 2D poses into 3D players with Global IDs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ..calibration import CameraModel
from ..config import FusionConfig
from ..detection.reid import reid_distance
from ..skeleton import root_position
from ..types import PersonDetection2D, Player3D
from .association import GlobalIdManager, progressive_associate
from .epipolar import keypoint_ray_cost
from .triangulation import TriangulationResult, triangulate_points


class PlayerFuser:
    def __init__(self, cfg: FusionConfig, cameras: Mapping[str, CameraModel]):
        self.cfg = cfg
        self.cameras = dict(cameras)
        self.ids = GlobalIdManager(cfg)

    def _pair_cost(
        self, cam_a: str, a: PersonDetection2D, cam_b: str, b: PersonDetection2D
    ) -> float:
        cfg = self.cfg
        geo = keypoint_ray_cost(
            self.cameras[cam_a], a.keypoints, self.cameras[cam_b], b.keypoints,
            conf_min=cfg.kp_conf_min, min_common=cfg.min_common_keypoints,
        )  # fmt: skip
        if not np.isfinite(geo) or geo > cfg.epipolar_max_dist_m:
            return float("inf")  # epipolar gate: rays must (nearly) intersect
        return geo / cfg.epipolar_max_dist_m + cfg.reid_weight * reid_distance(
            a.embedding, b.embedding
        )

    def build_clusters(
        self, people_by_cam: Mapping[str, Sequence[PersonDetection2D]]
    ) -> list[
        tuple[dict[str, PersonDetection2D], TriangulationResult, np.ndarray, np.ndarray | None]
    ]:
        """Group detections of one person across cameras and triangulate each group.

        Returns ``(cluster, triangulation, mean_confidence, root)`` for every group that could be
        reconstructed (at least ``min_views`` cameras and some finite keypoints).
        """
        cfg = self.cfg
        clusters = progressive_associate(people_by_cam, self._pair_cost)
        built = []
        for cluster in clusters:
            if len(cluster) < cfg.min_views:
                continue  # single-view detections cannot be triangulated
            cams = [self.cameras[c] for c in cluster]
            pts = np.stack([d.keypoints[:, :2] for d in cluster.values()])
            conf = np.stack([d.keypoints[:, 2] for d in cluster.values()])
            conf = np.where(conf >= cfg.kp_conf_min, conf, 0.0)
            tri = triangulate_points(
                cams, pts, conf, min_views=cfg.min_views, outlier_px=cfg.reproj_outlier_px
            )
            if not np.isfinite(tri.xyz).any():
                continue
            mean_conf = conf.sum(axis=0) / np.maximum((conf > 0).sum(axis=0), 1)
            built.append((cluster, tri, mean_conf, root_position(tri.xyz)))
        return built

    def fuse(
        self, people_by_cam: Mapping[str, Sequence[PersonDetection2D]], t: float
    ) -> list[Player3D]:
        built = self.build_clusters(people_by_cam)

        gids = self.ids.assign([b[0] for b in built], [b[3] for b in built], t)

        players = [
            Player3D(
                global_id=gid,
                keypoints=tri.xyz,
                confidence=mean_conf,
                n_views=tri.n_views,
                reproj_error_px=tri.reproj_px,
                source_tracks={cam: det.local_track_id for cam, det in cluster.items()},
            )
            for gid, (cluster, tri, mean_conf, _root) in zip(gids, built, strict=True)
        ]
        return sorted(players, key=lambda p: p.global_id)

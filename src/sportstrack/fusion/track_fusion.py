"""Stage 4 for crowded scenes: **track-first** multi-camera player fusion.

The per-frame fuser (:class:`~sportstrack.fusion.player_fusion.PlayerFuser`) clusters detections
across cameras from scratch every frame and then asks "which known player is this?".  In a scrum
that question has no good answer: bodies overlap, rays from different players nearly intersect, a
camera's own tracker swaps two IDs, and players are hidden for seconds at a time.

This fuser turns the question around.  Every player is a *track* with a motion model (a Kalman
filter on the hip centre).  Each frame:

1. every track is predicted forward and **reprojected into every camera**; each camera's
   detections are assigned to the tracks by pose agreement (+ appearance + the camera's own tracker
   ID as a hint) with the Hungarian algorithm - motion and geometry, not luck, keep neighbours apart;
2. the views assigned to one track must agree with each other (epipolar check); a view that
   contradicts the rest - typically one camera's tracker swapped two players - is dropped;
3. a track seen by two or more cameras is triangulated; seen by **one** camera it is still updated
   (the keypoint rays are intersected with the planes where those body parts must be); seen by none
   it *coasts* on its motion model, flagged ``predicted`` - the ID survives the occlusion;
4. only the detections nobody claimed are clustered across cameras to start new tracks, and those
   are first offered to coasting / recently lost tracks (re-identification) before getting a new ID.
"""

from __future__ import annotations

import math
import warnings
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..calibration import CameraModel
from ..config import FusionConfig
from ..detection.reid import reid_distance
from ..filtering.player_kalman import PlayerKalman
from ..skeleton import KP, NUM_KEYPOINTS, root_position, standing_height_offsets
from ..types import PersonDetection2D, Player3D
from .player_fusion import PlayerFuser
from .triangulation import TriangulationResult, triangulate_points

_BIG = 1e9
CORE = np.zeros(NUM_KEYPOINTS, bool)
CORE[[KP["nose"], KP["left_shoulder"], KP["right_shoulder"], KP["left_hip"], KP["right_hip"]]] = (
    True
)
_STAND = standing_height_offsets()


@dataclass
class _Track:
    id: int
    kf: PlayerKalman
    offsets: np.ndarray  # (17, 3) keypoint positions relative to the root
    pose: np.ndarray  # (17, 3) last measured 3D keypoints (NaN where not measured)
    conf: np.ndarray  # (17,)
    reproj: np.ndarray  # (17,)
    n_views_kp: np.ndarray  # (17,)
    embedding: np.ndarray | None
    born_t: float
    last_obs_t: float
    local_ids: dict[str, int] = field(default_factory=dict)
    hits: int = 1
    misses: int = 0  # consecutive frames without any usable detection
    confirmed: bool = False
    views: int = 0  # cameras that contributed this frame
    mono: bool = False
    mono_streak: int = 0  # consecutive frames followed by a single camera only
    cams: set[str] = field(default_factory=set)  # cameras that contributed this frame
    exp_cams: set[str] = field(default_factory=set)  # cameras that should clearly see it
    window: deque = field(default_factory=deque)  # recent (views used, views expected) pairs
    life_ok: int = 0  # views used / expected over the whole life
    life_exp: int = 0
    team: int | None = None


def _unit(v: np.ndarray | None) -> np.ndarray | None:
    if v is None:
        return None
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else None


def _masked_median(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median over the last axis counting only ``mask``; (median, count).  inf where nothing counts."""
    x = np.where(mask, values, np.inf)
    x.sort(axis=-1)
    cnt = mask.sum(axis=-1)
    idx = np.maximum((cnt - 1) // 2, 0)
    med = np.take_along_axis(x, idx[..., None], axis=-1)[..., 0]
    return np.where(cnt > 0, med, np.inf), cnt


def _iou_matrix(boxes: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = (boxes[:, i] for i in range(4))
    iw = np.clip(np.minimum(x2[:, None], x2[None]) - np.maximum(x1[:, None], x1[None]), 0, None)
    ih = np.clip(np.minimum(y2[:, None], y2[None]) - np.maximum(y1[:, None], y1[None]), 0, None)
    inter = iw * ih
    area = (x2 - x1) * (y2 - y1)
    return inter / np.maximum(area[:, None] + area[None] - inter, 1e-9)


class TrackFuser:
    """Same interface as :class:`PlayerFuser` (``fuse(people_by_cam, t) -> list[Player3D]``)."""

    def __init__(self, cfg: FusionConfig, cameras: Mapping[str, CameraModel]):
        self.cfg = cfg
        self.cameras = dict(cameras)
        self._seeder = PlayerFuser(cfg, cameras)  # cross-camera clustering of unclaimed detections
        self.tracks: dict[int, _Track] = {}
        self.lost: dict[int, _Track] = {}
        self._next_id = 1
        self._last_t: float | None = None
        self._dup_frames: dict[tuple[int, int], int] = {}
        self._team_centers: np.ndarray | None = None
        self._team_t = -1e9
        self.stats = defaultdict(int)  # counters for diagnostics

    # ------------------------------------------------------------------ public
    def fuse(
        self, people_by_cam: Mapping[str, Sequence[PersonDetection2D]], t: float
    ) -> list[Player3D]:
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        for tr in self.tracks.values():
            tr.kf.predict(dt)
            tr.views, tr.mono, tr.cams = 0, False, set()
            tr.exp_cams = set()

        assigned, leftover = self._associate(people_by_cam)
        updated: set[int] = set()
        for tid, views in assigned.items():
            tr = self.tracks[tid]
            ok, used = self._update(tr, views, t)
            for cam, det in views.items():
                if cam not in used:
                    leftover[cam].append(det)
            if ok:
                updated.add(tid)

        self._seed(leftover, updated, t, people_by_cam)
        self._maintain(updated, t, dt)
        self._assign_teams(t)
        return self._output(t)

    # ------------------------------------------------------------------ association
    def _associate(
        self, people_by_cam: Mapping[str, Sequence[PersonDetection2D]]
    ) -> tuple[dict[int, dict[str, PersonDetection2D]], dict[str, list[PersonDetection2D]]]:
        assigned: dict[int, dict[str, PersonDetection2D]] = defaultdict(dict)
        leftover: dict[str, list[PersonDetection2D]] = {}
        tracks = list(self.tracks.values())
        for cam, dets in people_by_cam.items():
            dets = list(dets)
            leftover[cam] = []
            if not tracks:
                leftover[cam] = dets
                continue
            cost, clear = self._cost(cam, tracks, dets)
            for i, tr in enumerate(tracks):
                if clear[i]:
                    tr.exp_cams.add(cam)
            if not dets:
                continue
            rows, cols = linear_sum_assignment(cost)
            taken: set[int] = set()
            for r, c in zip(rows, cols, strict=True):
                if cost[r, c] < _BIG:
                    assigned[tracks[r].id][cam] = dets[c]
                    taken.add(c)
            leftover[cam] = [d for i, d in enumerate(dets) if i not in taken]
        return assigned, leftover

    def _cost(
        self, cam_id: str, tracks: list[_Track], dets: list[PersonDetection2D]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Association costs (T, N) plus, per track, whether this camera should clearly see it."""
        cfg, cam = self.cfg, self.cameras[cam_id]
        T, N = len(tracks), len(dets)
        w, h = cam.image_size
        poses = np.stack([tr.kf.position + tr.offsets for tr in tracks])  # (T, 17, 3)
        pts = poses.reshape(-1, 3)
        uv = cam.project(pts).reshape(T, NUM_KEYPOINTS, 2)
        depth = cam.depth(pts).reshape(T, NUM_KEYPOINTS)
        margin = 0.25
        valid = (
            (depth > 0.5)
            & (uv[..., 0] > -margin * w)
            & (uv[..., 0] < (1 + margin) * w)
            & (uv[..., 1] > -margin * h)
            & (uv[..., 1] < (1 + margin) * h)
        )
        ys = np.where(valid, uv[..., 1], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            height = np.nan_to_num(np.nanmax(ys, axis=1) - np.nanmin(ys, axis=1), nan=0.0)
        height = np.maximum(height, 20.0)
        clear = self._clear_view(cam, uv, depth)
        if not dets:
            return np.zeros((T, 0)), clear

        kp = np.stack([d.keypoints for d in dets])  # (N, 17, 3)
        seen = kp[..., 2] > 0
        diff = np.linalg.norm(uv[:, None, :, :] - kp[None, :, :, 0:2], axis=-1)  # (T, N, 17)
        both = valid[:, None, :] & seen[None, :, :]
        core_med, core_n = _masked_median(diff, both & CORE[None, None, :])
        all_med, all_n = _masked_median(diff, both)
        px = np.where(core_n >= 2, core_med, np.where(all_n >= 3, all_med, np.inf))
        geo = px / height[:, None]  # pose mismatch in body heights

        emb_t = np.stack(
            [tr.embedding if tr.embedding is not None else np.zeros(16) for tr in tracks]
        )
        emb_d = np.stack(
            [d.embedding if d.embedding is not None else np.zeros(emb_t.shape[1]) for d in dets]
        )
        nt, nd = np.linalg.norm(emb_t, axis=1), np.linalg.norm(emb_d, axis=1)
        cos = (emb_t @ emb_d.T) / np.maximum(nt[:, None] * nd[None, :], 1e-12)
        app = np.where((nt[:, None] > 0) & (nd[None, :] > 0), 0.5 * (1.0 - cos), 0.0)

        bonus = np.zeros((T, N))
        crowded = np.zeros(N, bool)
        if N > 1:
            iou = _iou_matrix(np.stack([d.bbox_xyxy for d in dets]))
            np.fill_diagonal(iou, 0.0)
            crowded = (iou > 0.25).any(axis=1)  # a camera tracker is least trustworthy here
        for j, d in enumerate(dets):
            if d.local_track_id < 0:
                continue
            for i, tr in enumerate(tracks):
                if tr.local_ids.get(cam_id) == d.local_track_id:
                    bonus[i, j] = cfg.track_local_id_bonus * (0.25 if crowded[j] else 1.0)
        # a track followed by one camera only is the likelier ghost: let a multi-view track win ties
        penalty = np.array(
            [cfg.track_mono_penalty * min(1.0, tr.mono_streak / 10.0) for tr in tracks]
        )
        total = geo + cfg.track_appearance_weight * app - bonus + penalty[:, None]
        return np.where(geo <= cfg.track_gate_bodies, total, _BIG), clear

    @staticmethod
    def _clear_view(cam: CameraModel, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """Per track (uv/depth are (T, 17, ...)): is it well inside the image and unobstructed?

        Obstructed = most of its projected skeleton box is covered by that of a nearer track.
        """
        w, h = cam.image_size
        inside = (
            (depth > 0.5)
            & (uv[..., 0] >= 0)
            & (uv[..., 0] < w)
            & (uv[..., 1] >= 0)
            & (uv[..., 1] < h)
        )
        mostly_in = inside.sum(axis=1) >= 10
        xs, ys = np.where(inside, uv[..., 0], np.nan), np.where(inside, uv[..., 1], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            x1, x2 = np.nan_to_num(np.nanmin(xs, axis=1)), np.nan_to_num(np.nanmax(xs, axis=1))
            y1, y2 = np.nan_to_num(np.nanmin(ys, axis=1)), np.nan_to_num(np.nanmax(ys, axis=1))
        area = np.maximum((x2 - x1) * (y2 - y1), 1.0)
        iw = np.clip(np.minimum(x2[:, None], x2[None]) - np.maximum(x1[:, None], x1[None]), 0, None)
        ih = np.clip(np.minimum(y2[:, None], y2[None]) - np.maximum(y1[:, None], y1[None]), 0, None)
        cover = iw * ih / area[:, None]  # share of i's box hidden behind j's box
        root_depth = depth[:, [KP["left_hip"], KP["right_hip"]]].mean(axis=1)
        nearer = root_depth[None, :] < root_depth[:, None] - 0.5
        return mostly_in & ~((cover > 0.4) & nearer).any(axis=1)

    # ------------------------------------------------------------------ updating
    def _shed_foreign(self, views, tri, conf, root):
        """Drop cameras whose keypoints do not fit the fused pose (they saw somebody else)."""
        views = dict(views)
        while len(views) >= 2:
            res = self._view_residuals(views, tri)
            worst = max(res, key=lambda c: res[c])
            if res[worst] <= self.cfg.track_view_outlier * self._seed_limit_px(views):
                break
            del views[worst]
            self.stats["views_shed"] += 1
            rebuilt = self._triangulate(views) if len(views) >= 2 else None
            if rebuilt is None:
                break
            tri, conf, root = rebuilt
        return views, tri, conf, root

    def _update(
        self, tr: _Track, views: dict[str, PersonDetection2D], t: float
    ) -> tuple[bool, dict[str, PersonDetection2D]]:
        """Fold this frame's detections into ``tr``; returns (updated, the views actually used)."""
        cfg = self.cfg
        pred = tr.kf.position
        views = dict(views)
        if len(views) >= 2:
            tri_res = self._triangulate(views)
            if tri_res is not None:
                views, tri, conf, root = self._shed_foreign(views, *tri_res)
                if len(views) >= 2 and self._plausible(tr, root, t):
                    err = (
                        float(np.nanmean(tri.reproj_px))
                        if np.isfinite(tri.reproj_px).any()
                        else 0.0
                    )
                    self._fuse_root(tr, root, cfg.track_meas_noise_m * (1.0 + 0.1 * err))
                    fin = np.isfinite(tri.xyz).all(axis=1)
                    new_off = np.where(fin[:, None], tri.xyz - root, tr.offsets)
                    tr.offsets = np.where(
                        fin[:, None], 0.7 * tr.offsets + 0.3 * new_off, tr.offsets
                    )
                    tr.pose, tr.conf = tri.xyz, conf
                    tr.reproj, tr.n_views_kp = tri.reproj_px, tri.n_views
                    self._touch(tr, views, t, mono=False)
                    return True, views
        if not tr.confirmed or not views:
            return False, {}  # a tentative track only grows on multi-camera evidence
        # single view (or a triangulation that failed / was implausible): ground-plane update
        cam, det = max(views.items(), key=lambda kv: float(np.sum(kv[1].keypoints[:, 2] > 0)))
        lifted = self._lift(self.cameras[cam], det, tr)
        if lifted is None:
            return False, {}
        root_xy, pose = lifted
        meas = np.array([root_xy[0], root_xy[1], pred[2]])
        cam_model = self.cameras[cam]
        ray = meas[:2] - cam_model.center[:2]
        ground = float(np.hypot(ray[0], ray[1]))
        w = ray / ground if ground > 1e-6 else np.array([1.0, 0.0])  # along the line of sight
        u = np.array([-w[1], w[0]])  # across it
        dist = float(np.linalg.norm(cam_model.center - meas))
        sig_lat = max(0.06, cfg.track_mono_px * dist / float(cam_model.K[0, 0]))
        sig_dep = cfg.track_mono_noise_m * (0.7 + ground / 60.0)
        if not self._plausible(tr, meas, t, axes=(u, w), sigma=sig_lat, sigma_along=sig_dep):
            return False, {}
        R = np.zeros((3, 3))
        R[:2, :2] = sig_lat**2 * np.outer(u, u) + sig_dep**2 * np.outer(w, w)
        R[2, 2] = 100.0  # height is not measured
        self._fuse_root(tr, meas, R, resync=False)
        tr.pose = pose
        tr.conf = np.where(det.keypoints[:, 2] > 0, det.keypoints[:, 2], 0.0)
        tr.reproj = np.full(NUM_KEYPOINTS, np.nan)
        tr.n_views_kp = np.where(np.isfinite(pose).all(axis=1), 1, 0)
        self._touch(tr, {cam: det}, t, mono=True)
        return True, {cam: det}

    def _fuse_root(
        self, tr: _Track, meas: np.ndarray, sigma: np.ndarray | float, resync: bool = True
    ) -> None:
        """Kalman update - or a restart when the prediction was plainly wrong.

        A jump of more than ``track_resync_m`` (+3 sigma) in one step is not a manoeuvre, it is the
        track having been somewhere else.  Smoothing across it would invent a 60 m/s velocity, so
        the filter is restarted at the measurement instead.
        """
        cfg = self.cfg
        innov = float(np.linalg.norm(meas[:2] - tr.kf.position[:2]))
        if resync and innov > cfg.track_resync_m + 3.0 * tr.kf.position_std:
            keep = 0.5 if tr.hits >= 10 else 0.0
            tr.kf.reset(meas, tr.kf.velocity * keep)
            self.stats["resync"] += 1
            return
        tr.kf.update(meas, sigma)
        tr.kf.limit_speed(cfg.track_max_speed_mps)

    def _plausible(
        self,
        tr: _Track,
        root: np.ndarray,
        t: float,
        axes: tuple[np.ndarray, np.ndarray] | None = None,
        sigma: float | None = None,
        sigma_along: float | None = None,
    ) -> bool:
        """Reject a measurement the track's own uncertainty cannot explain (a mis-association).

        A tracked player is predicted to a few centimetres, so a "measurement" a metre away is a
        different person or a bad triangulation, not a manoeuvre; a player nobody has seen for a
        while has grown uncertainty and accepts a correspondingly larger move.  With
        ``axes = (across, along)`` the measurement is a one-camera sighting, judged across the
        line of sight with ``sigma`` and along it with the (larger) ``sigma_along``.
        """
        cfg = self.cfg
        pos_std = tr.kf.position_std
        across = cfg.track_gate_sigma * math.hypot(pos_std, sigma or cfg.track_meas_noise_m) + 0.15
        delta = root[:2] - tr.kf.position[:2]
        if axes is None:
            ok = float(np.linalg.norm(delta)) <= across
        else:
            u, w = axes
            along = cfg.track_gate_sigma * math.hypot(pos_std, sigma_along or 1.0) + 0.15
            ok = abs(float(delta @ u)) <= across and abs(float(delta @ w)) <= along
        if not ok:
            self.stats["implausible"] += 1
        return ok

    def _lift(
        self, cam: CameraModel, det: PersonDetection2D, tr: _Track
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """One camera: put each seen keypoint on the plane at its expected height; derive the root."""
        seen = det.keypoints[:, 2] > 0
        if int(seen.sum()) < 3:
            return None
        origin, rays = cam.rays(det.keypoints[seen, :2])
        z0 = tr.kf.position[2]
        plane = z0 + tr.offsets[seen, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (plane - origin[2]) / rays[:, 2]
        good = np.isfinite(s) & (s > 0) & (rays[:, 2] < -0.01)
        if int(good.sum()) < 2:
            return None
        pts = origin[None, :] + s[:, None] * rays
        idx = np.flatnonzero(seen)
        root_xy = np.median(pts[good, :2] - tr.offsets[idx[good], :2], axis=0)
        pose = np.full((NUM_KEYPOINTS, 3), np.nan)
        pose[idx[good]] = pts[good]
        return root_xy, pose

    def _touch(self, tr: _Track, views: dict[str, PersonDetection2D], t: float, mono: bool) -> None:
        tr.hits += 1
        tr.misses = 0
        tr.last_obs_t = t
        tr.views, tr.mono, tr.cams = len(views), mono, set(views)
        tr.mono_streak = tr.mono_streak + 1 if mono else 0
        embs = [d.embedding for d in views.values() if d.embedding is not None]
        if embs:
            mean = _unit(np.mean(embs, axis=0))
            tr.embedding = (
                mean if tr.embedding is None else _unit(0.92 * tr.embedding + 0.08 * mean)
            )
        for cam, det in views.items():
            if det.local_track_id >= 0:
                tr.local_ids[cam] = det.local_track_id
        if not tr.confirmed and tr.hits >= self.cfg.track_confirm_hits:
            tr.confirmed = True

    # ------------------------------------------------------------------ new tracks, re-identification
    def _triangulate(
        self, cluster: Mapping[str, PersonDetection2D]
    ) -> tuple[TriangulationResult, np.ndarray, np.ndarray] | None:
        cfg = self.cfg
        cams = [self.cameras[c] for c in cluster]
        pts = np.stack([d.keypoints[:, :2] for d in cluster.values()])
        conf = np.stack([d.keypoints[:, 2] for d in cluster.values()])
        conf = np.where(conf >= cfg.kp_conf_min, conf, 0.0)
        tri = triangulate_points(
            cams, pts, conf, min_views=cfg.min_views, outlier_px=cfg.reproj_outlier_px
        )
        if not np.isfinite(tri.xyz).any():
            return None
        root = root_position(tri.xyz)
        if root is None or not np.isfinite(root).all():
            return None
        mean_conf = conf.sum(axis=0) / np.maximum((conf > 0).sum(axis=0), 1)
        return tri, mean_conf, root

    def _view_residuals(
        self, cluster: Mapping[str, PersonDetection2D], tri: TriangulationResult
    ) -> dict[str, float]:
        """How far each member camera's keypoints are from the reprojected 3D pose (median px)."""
        ok = np.isfinite(tri.xyz).all(axis=1)
        safe = np.where(ok[:, None], tri.xyz, 0.0)
        out: dict[str, float] = {}
        for cam_id, det in cluster.items():
            uv = self.cameras[cam_id].project(safe)
            seen = ok & (det.keypoints[:, 2] >= self.cfg.kp_conf_min)
            if int(seen.sum()) < 3:
                out[cam_id] = float("inf")
            else:
                out[cam_id] = float(
                    np.median(np.linalg.norm(uv[seen] - det.keypoints[seen, :2], axis=1))
                )
        return out

    def _seed_limit_px(self, cluster: Mapping[str, PersonDetection2D]) -> float:
        heights = [float(d.bbox_xyxy[3] - d.bbox_xyxy[1]) for d in cluster.values()]
        return max(
            self.cfg.track_seed_min_px, self.cfg.track_seed_reproj_frac * float(np.median(heights))
        )

    def _purify(self, cluster, tri, mean_conf, root):
        """Make a seed cluster self-consistent: shed the camera that disagrees most until it is.

        Two players standing in line with a camera pair can be fused into one phantom whose rays
        only *almost* meet.  Such a cluster has a visibly larger reprojection error than a real one;
        peeling off the worst view usually leaves the larger of the two people intact, and the shed
        detections get another chance to form their own cluster.
        """
        cluster = dict(cluster)
        shed = False
        while len(cluster) >= self.cfg.min_views:
            err = float(np.nanmean(tri.reproj_px)) if np.isfinite(tri.reproj_px).any() else 0.0
            limit = self._seed_limit_px(cluster)
            res = self._view_residuals(cluster, tri)
            worst = max(res, key=lambda c: res[c])
            # the triangulation silently discards views it cannot fit, which would leave a clean
            # mean error: every member has to agree with the fused pose
            if err <= limit and res[worst] <= self.cfg.track_view_outlier * limit:
                self.stats["clusters_purified"] += int(shed)
                return cluster, tri, mean_conf, root
            del cluster[worst]
            shed = True
            rebuilt = self._triangulate(cluster) if len(cluster) >= self.cfg.min_views else None
            if rebuilt is None:
                break
            tri, mean_conf, root = rebuilt
        self.stats["seeds_rejected"] += 1
        return None

    def _contradicted(
        self,
        cluster: Mapping[str, PersonDetection2D],
        tri: TriangulationResult,
        people_by_cam: Mapping[str, Sequence[PersonDetection2D]],
    ) -> bool:
        """Do cameras outside the cluster, which should plainly see this person, see nobody there?

        A real player is visible - or visibly hidden behind somebody - from most cameras; a phantom
        built from a few cameras that happen to agree is not.
        """
        ok = np.isfinite(tri.xyz).all(axis=1)
        pose = np.where(ok[:, None], tri.xyz, 0.0)
        gate = self.cfg.track_gate_bodies
        clear_empty = 0
        for cam_id, cam in self.cameras.items():
            if cam_id in cluster:
                continue
            w, h = cam.image_size
            uv, depth = cam.project(pose), cam.depth(pose)
            inside = (
                ok
                & (depth > 0.5)
                & (uv[:, 0] >= 0)
                & (uv[:, 0] < w)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < h)
            )
            if int(inside.sum()) < 10:
                continue  # mostly out of this camera's view
            box = np.array(
                [uv[inside, 0].min(), uv[inside, 1].min(), uv[inside, 0].max(), uv[inside, 1].max()]
            )
            height = max(float(box[3] - box[1]), 20.0)
            seen_here = False
            hidden = False
            for d in people_by_cam.get(cam_id, ()):
                kp = d.keypoints
                both = inside & (kp[:, 2] > 0)
                if int(both.sum()) >= 3:
                    mismatch = float(np.median(np.linalg.norm(uv[both] - kp[both, :2], axis=1)))
                    if mismatch / height <= gate:
                        seen_here = True
                        break
                bx = d.bbox_xyxy
                iw = max(0.0, min(box[2], bx[2]) - max(box[0], bx[0]))
                ih = max(0.0, min(box[3], bx[3]) - max(box[1], bx[1]))
                area = max((box[2] - box[0]) * (box[3] - box[1]), 1.0)
                if iw * ih / area > 0.4 and bx[3] > box[3] - 2.0:  # a nearer person covers it
                    hidden = True
            if not seen_here and not hidden:
                clear_empty += 1
        return clear_empty >= 2

    def _merge_split(self, built: list[tuple]) -> list[tuple]:
        """Join clusters that are one person seen by two disjoint sets of cameras."""
        out = list(built)
        merged = True
        while merged and len(out) > 1:
            merged = False
            for i, j in combinations(range(len(out)), 2):
                (ci, _, _, ri), (cj, _, _, rj) = out[i], out[j]
                if set(ci) & set(cj) or np.linalg.norm(ri[:2] - rj[:2]) > self.cfg.track_dup_dist_m:
                    continue
                union = {**ci, **cj}
                rebuilt = self._triangulate(union)
                if rebuilt is None:
                    continue
                tri, conf, root = rebuilt
                err = float(np.nanmean(tri.reproj_px)) if np.isfinite(tri.reproj_px).any() else 0.0
                if err <= self._seed_limit_px(union):
                    out[i] = (union, tri, conf, root)
                    del out[j]
                    self.stats["seeds_merged"] += 1
                    merged = True
                    break
        return out

    def _seed(
        self,
        leftover: dict[str, list[PersonDetection2D]],
        updated: set[int],
        t: float,
        people_by_cam: Mapping[str, Sequence[PersonDetection2D]],
    ) -> None:
        cfg = self.cfg
        pool = {c: list(v) for c, v in leftover.items() if v}
        built: list[tuple] = []
        for _ in range(3):  # peel off the clean clusters, then retry what did not fit
            if sum(len(v) for v in pool.values()) < 2:
                break
            taken: set[int] = set()
            for cluster, tri, mean_conf, root in self._seeder.build_clusters(pool):
                if root is None or not np.isfinite(root).all():
                    continue
                pure = self._purify(cluster, tri, mean_conf, root)
                if pure is not None and self._contradicted(pure[0], pure[1], people_by_cam):
                    self.stats["seeds_contradicted"] += 1
                    pure = None
                if pure is not None:
                    built.append(pure)
                    taken.update(id(d) for d in pure[0].values())
            if not taken:
                break
            pool = {c: [d for d in v if id(d) not in taken] for c, v in pool.items()}
        built = self._merge_split(built)
        # leftovers right next to a player who was just seen, from other cameras, are that player
        near = [(tr.kf.position, tr.cams) for tr in self.tracks.values() if tr.id in updated]
        fresh = []
        for item in built:
            cluster, root = item[0], item[3]
            if any(
                np.linalg.norm(root[:2] - pos[:2]) < 1.5 * cfg.track_dup_dist_m
                and not set(cluster) & cams
                for pos, cams in near
            ):
                self.stats["seeds_duplicate"] += 1
            else:
                fresh.append(item)
        built = fresh
        if not built:
            return
        cands = [tr for tr in self.tracks.values() if tr.id not in updated] + list(
            self.lost.values()
        )
        roots = [b[3] for b in built]
        embs = []
        for b in built:
            es = [d.embedding for d in b[0].values() if d.embedding is not None]
            embs.append(_unit(np.mean(es, axis=0)) if es else None)
        claimed: dict[int, int] = {}
        if cands:
            cost = np.full((len(built), len(cands)), _BIG)
            for i, root in enumerate(roots):
                for j, tr in enumerate(cands):
                    age = max(t - tr.last_obs_t, 0.0)
                    gate = min(12.0, 1.0 + 4.0 * age)
                    d = float(np.linalg.norm(root[:2] - tr.kf.position[:2]))
                    if d <= gate:
                        cost[i, j] = d / gate + cfg.track_appearance_weight * reid_distance(
                            embs[i], tr.embedding
                        )
            rows, cols = linear_sum_assignment(cost)
            claimed = {int(r): int(c) for r, c in zip(rows, cols, strict=True) if cost[r, c] < _BIG}
        for i, (cluster, tri, mean_conf, root) in enumerate(built):
            if i in claimed:
                tr = cands[claimed[i]]
                if tr.id in self.lost:
                    del self.lost[tr.id]
                    tr.kf.reset(root, tr.kf.velocity * 0.3)
                    self.tracks[tr.id] = tr
                    self.stats["reidentified"] += 1
                else:
                    self._fuse_root(tr, root, cfg.track_meas_noise_m * 2.0)
                self._adopt(tr, cluster, tri, mean_conf, root, t)
                updated.add(tr.id)
            else:
                updated.add(self._new_track(cluster, tri, mean_conf, root, embs[i], t).id)

    def _adopt(self, tr: _Track, cluster, tri, mean_conf, root, t: float) -> None:
        fin = np.isfinite(tri.xyz).all(axis=1)
        tr.offsets = np.where(fin[:, None], 0.7 * tr.offsets + 0.3 * (tri.xyz - root), tr.offsets)
        tr.pose, tr.conf, tr.reproj, tr.n_views_kp = tri.xyz, mean_conf, tri.reproj_px, tri.n_views
        self._touch(tr, cluster, t, mono=False)

    def _new_track(self, cluster, tri, mean_conf, root, emb, t: float) -> _Track:
        fin = np.isfinite(tri.xyz).all(axis=1)
        offsets = np.zeros((NUM_KEYPOINTS, 3))
        offsets[:, 2] = _STAND
        offsets[fin] = tri.xyz[fin] - root
        tr = _Track(
            id=self._next_id, kf=PlayerKalman(root, accel_h=self.cfg.track_accel_noise_mps2), offsets=offsets, pose=tri.xyz, conf=mean_conf,
            reproj=tri.reproj_px, n_views_kp=tri.n_views, embedding=emb, born_t=t, last_obs_t=t, hits=1,
        )  # fmt: skip
        self._next_id += 1
        for cam, det in cluster.items():
            if det.local_track_id >= 0:
                tr.local_ids[cam] = det.local_track_id
        tr.views = len(cluster)
        # three agreeing cameras are confirmation enough; a two-camera seed has to be seen again
        tr.confirmed = len(cluster) >= 3 or tr.hits >= self.cfg.track_confirm_hits
        self.tracks[tr.id] = tr
        self.stats["created"] += 1
        return tr

    # ------------------------------------------------------------------ bookkeeping
    def _maintain(self, updated: set[int], t: float, dt: float) -> None:
        cfg = self.cfg
        for tid in list(self.tracks):
            tr = self.tracks[tid]
            if tid in updated:
                continue
            tr.misses += 1
            tr.kf.damp_velocity(dt, cfg.track_coast_tau_s)
            if not tr.confirmed:
                del self.tracks[tid]  # a tentative track must keep proving itself
                continue
            limit = (
                cfg.track_max_coast_s
                if tr.hits >= cfg.track_mature_hits
                else cfg.track_young_coast_s
            )
            if t - tr.last_obs_t > limit:
                if (
                    tr.hits >= cfg.track_mature_hits
                ):  # only a track with a real history is worth reviving
                    self.lost[tid] = tr
                del self.tracks[tid]
                self.stats["lost"] += 1
        for tid in list(self.lost):
            if t - self.lost[tid].last_obs_t > cfg.track_reid_max_age_s:
                del self.lost[tid]
        self._retire_phantoms(updated)
        self._merge_duplicates()
        # two tracks on one person: keep the one that is actually being observed
        live = [tr for tr in self.tracks.values() if tr.confirmed]
        for i in range(len(live)):
            for j in range(i + 1, len(live)):
                a, b = live[i], live[j]
                if (
                    a.id in self.tracks
                    and b.id in self.tracks
                    and np.linalg.norm(a.kf.position[:2] - b.kf.position[:2]) < 0.3
                    and (a.misses > 0) != (b.misses > 0)
                ):
                    drop = a if a.misses > 0 else b
                    self.lost[drop.id] = drop
                    del self.tracks[drop.id]
                    self.stats["duplicates_removed"] += 1

    def _retire_phantoms(self, updated: set[int]) -> None:
        """Retire tracks that cameras with a clear view keep failing to see."""
        cfg = self.cfg
        for tid in list(self.tracks):
            tr = self.tracks[tid]
            if not tr.confirmed:
                continue
            used, exp = len(tr.cams & tr.exp_cams), len(tr.exp_cams)
            tr.window.append((used, exp))
            tr.life_ok, tr.life_exp = tr.life_ok + used, tr.life_exp + exp
            while len(tr.window) > cfg.track_support_frames:
                tr.window.popleft()
            expected = sum(e for _, e in tr.window)
            if len(tr.window) < cfg.track_support_frames or expected < 2 * len(tr.window):
                continue  # not enough clear views to judge
            trusted = tr.life_ok / max(tr.life_exp, 1) >= cfg.track_phantom_life_ratio
            if not trusted and sum(o for o, _ in tr.window) / expected < cfg.track_min_support:
                del self.tracks[tid]  # a phantom must not lend its ID to somebody real
                updated.discard(tid)
                self.stats["phantoms_retired"] += 1

    def _merge_duplicates(self) -> None:
        """One person, two tracks: they sit on top of each other and never both see the same camera.

        (Two real players in a tackle are close too, but each of them has their *own* detection in
        every camera that sees them, so they do share cameras.)
        """
        cfg = self.cfg
        live = [tr for tr in self.tracks.values() if tr.confirmed and tr.cams]
        now: set[tuple[int, int]] = set()
        for a, b in combinations(live, 2):
            close = np.linalg.norm(a.kf.position[:2] - b.kf.position[:2]) < cfg.track_dup_dist_m
            if close and not (a.cams & b.cams):
                key = (min(a.id, b.id), max(a.id, b.id))
                now.add(key)
                self._dup_frames[key] = self._dup_frames.get(key, 0) + 1
        self._dup_frames = {k: v for k, v in self._dup_frames.items() if k in now}
        for (i, j), n in list(self._dup_frames.items()):
            if n < cfg.track_dup_frames or i not in self.tracks or j not in self.tracks:
                continue
            a, b = self.tracks[i], self.tracks[j]
            keep, drop = (a, b) if (a.hits, -a.id) >= (b.hits, -b.id) else (b, a)
            for cam, lid in drop.local_ids.items():
                keep.local_ids.setdefault(cam, lid)
            del self.tracks[drop.id]
            del self._dup_frames[(i, j)]
            self.stats["duplicates_merged"] += 1

    def _assign_teams(self, t: float) -> None:
        """Group the tracks by jersey colour.

        Every two seconds the groups are found afresh (deterministic farthest-point k-means on
        the appearance embeddings) - a partition made early, from the few players tracked so far,
        must not stick - and then matched to the previous groups so each team keeps its label.
        The very first labelling orders the groups by size: the smallest (officials) comes last.
        """
        k = self.cfg.team_clusters
        if k < 2:
            return
        tracks = [
            tr
            for tr in self.tracks.values()
            if tr.confirmed and tr.embedding is not None and tr.hits >= self.cfg.track_mature_hits
        ]
        if len(tracks) < max(2 * k, 6):
            return
        if self._team_centers is None or t - self._team_t >= 2.0:
            X = np.stack([tr.embedding for tr in tracks])
            X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
            first = int(np.argmax(np.linalg.norm(X - X.mean(axis=0), axis=1)))
            centers = [X[first]]
            while len(centers) < k:
                d = np.min([np.linalg.norm(X - c, axis=1) for c in centers], axis=0)
                centers.append(X[int(np.argmax(d))])
            centers = np.stack(centers)
            for _ in range(15):
                labels = np.argmin(np.linalg.norm(X[:, None] - centers[None], axis=2), axis=1)
                new = np.stack(
                    [
                        X[labels == j].mean(axis=0) if (labels == j).any() else centers[j]
                        for j in range(k)
                    ]
                )
                new /= np.maximum(np.linalg.norm(new, axis=1, keepdims=True), 1e-12)
                if np.allclose(new, centers):
                    break
                centers = new
            sizes = np.bincount(labels, minlength=k)
            # with three or more groups the smallest one (officials) is always the last label; the
            # others keep the label of the old group they are closest to
            small = int(np.argmin(sizes)) if k >= 3 else None
            rest = [j for j in range(k) if j != small]
            if self._team_centers is None:
                order_rest = sorted(rest, key=lambda j: -sizes[j])
            else:
                cost = np.linalg.norm(
                    self._team_centers[: len(rest), None] - centers[rest][None], axis=2
                )
                rows, cols = linear_sum_assignment(cost)
                order_rest = [rest[c] for c in cols[np.argsort(rows)]]
            order = order_rest + ([] if small is None else [small])
            self._team_centers, self._team_t = centers[order], t
        for tr in self.tracks.values():
            if tr.embedding is not None and tr.confirmed:
                e = tr.embedding / max(float(np.linalg.norm(tr.embedding)), 1e-12)
                tr.team = int(np.argmin(np.linalg.norm(self._team_centers - e, axis=1)))

    def _output(self, t: float) -> list[Player3D]:
        out: list[Player3D] = []
        for tr in self.tracks.values():
            if not tr.confirmed:
                continue
            predicted = tr.misses > 0
            root = tr.kf.position
            if predicted:
                kps = root + tr.offsets
                n_views = np.zeros(NUM_KEYPOINTS, dtype=int)
                conf = np.full(NUM_KEYPOINTS, 0.2)
                reproj = np.full(NUM_KEYPOINTS, np.nan)
            else:
                kps, n_views, conf, reproj = (
                    tr.pose.copy(),
                    tr.n_views_kp.astype(int),
                    tr.conf.copy(),
                    tr.reproj.copy(),
                )
            out.append(
                Player3D(
                    global_id=tr.id, keypoints=kps, confidence=conf, n_views=n_views, reproj_error_px=reproj,
                    source_tracks={} if predicted else dict(tr.local_ids), predicted=predicted, team=tr.team,
                    root_filtered=root, root_velocity_mps=tr.kf.velocity,
                )
            )  # fmt: skip
        return sorted(out, key=lambda p: p.global_id)

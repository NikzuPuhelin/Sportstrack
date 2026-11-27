"""Synthetic multi-camera scene with known ground truth.

Lets the entire pipeline run - and be tested - without video files, calibration sessions or
model weights.  Players walk across a field and cross paths (a hard case for ID persistence),
a ball flies and bounces, and N calibrated cameras observe both through the same
:class:`~sportstrack.detection.base.PoseTracker` / ``EquipmentDetector`` interfaces that the real
YOLO wrappers implement.  Pixel noise, keypoint dropout, missed ball detections and a simulated
local-tracker ID swap can be dialled in.
"""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np

from .bench.metrics import count_id_switches, mpjpe
from .calibration import CameraModel, Intrinsics, look_at
from .skeleton import COCO_KEYPOINTS, KP, root_position
from .types import (
    CameraFrame,
    EquipmentDetection2D,
    FrameResult,
    PersonDetection2D,
    SyncedFrameSet,
)

BALL_LABEL = "sports ball"

# Standing pose in the player's local frame (metres): +x forward, +y left, +z up.
_BASE_POSE = {
    "nose": (0.09, 0.00, 1.62), "left_eye": (0.08, 0.03, 1.66), "right_eye": (0.08, -0.03, 1.66),
    "left_ear": (0.00, 0.08, 1.63), "right_ear": (0.00, -0.08, 1.63),
    "left_shoulder": (0.0, 0.20, 1.45), "right_shoulder": (0.0, -0.20, 1.45),
    "left_elbow": (0.0, 0.22, 1.17), "right_elbow": (0.0, -0.22, 1.17),
    "left_wrist": (0.0, 0.23, 0.92), "right_wrist": (0.0, -0.23, 0.92),
    "left_hip": (0.0, 0.10, 0.95), "right_hip": (0.0, -0.10, 0.95),
    "left_knee": (0.0, 0.10, 0.50), "right_knee": (0.0, -0.10, 0.50),
    "left_ankle": (0.0, 0.10, 0.08), "right_ankle": (0.0, -0.10, 0.08),
}  # fmt: skip
BASE_POSE = np.array([_BASE_POSE[n] for n in COCO_KEYPOINTS], dtype=float)


class SyntheticScene:
    def __init__(
        self,
        n_players: int = 2,
        n_cameras: int = 4,
        n_frames: int = 90,
        fps: float = 30.0,
        image_size: tuple[int, int] = (640, 360),
        noise_px: float = 0.7,
        keypoint_dropout: float = 0.0,
        ball_miss_prob: float = 0.0,
        swap_ids_at: dict[str, int] | None = None,
        seed: int = 0,
        camera_radius: float = 16.0,
        camera_height: float = 5.5,
        focal: float = 700.0,
    ):
        self.n_frames, self.fps, self.seed = n_frames, fps, seed
        self.noise_px = noise_px
        self.keypoint_dropout = keypoint_dropout
        self.ball_miss_prob = ball_miss_prob
        self.swap_ids_at = (
            swap_ids_at or {}
        )  # camera_id -> frame from which players 1 & 2 swap local IDs
        self.player_ids = list(range(1, n_players + 1))

        w, h = image_size
        K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]])
        dist = np.array([-0.05, 0.01, 0.0, 0.0, 0.0])  # mild barrel distortion
        self.cameras: dict[str, CameraModel] = {}
        for i in range(n_cameras):
            theta = 2 * np.pi * i / n_cameras + 0.35
            centre = np.array(
                [camera_radius * np.cos(theta), camera_radius * np.sin(theta), camera_height]
            )
            R, t = look_at(centre, np.array([0.0, 0.0, 1.0]))
            self.cameras[f"cam{i + 1}"] = CameraModel.from_intrinsics(
                f"cam{i + 1}", Intrinsics((w, h), K, dist), R, t
            )

        rng = np.random.default_rng(seed)
        self._appearance = {pid: self._unit(np.abs(rng.normal(size=16))) for pid in self.player_ids}
        self._ball = self._simulate_ball()

    # ------------------------------------------------------------------ ground truth
    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        return v / np.linalg.norm(v)

    def player_pose(self, pid: int, frame: int) -> np.ndarray:
        """True (17, 3) world keypoints of player ``pid`` at ``frame``."""
        t = frame / self.fps
        k = pid - 1
        s = 1.0 if k % 2 == 0 else -1.0  # alternate walking direction so paths cross mid-clip
        u = frame / max(self.n_frames - 1, 1)
        x = s * (-3.0 + 6.0 * u)
        y = 1.0 * (k - (len(self.player_ids) - 1) / 2)
        yaw = 0.0 if s > 0 else np.pi
        swing = np.sin(2 * np.pi * 1.5 * t + k)

        pose = BASE_POSE.copy()
        for side, sign in (("left", 1.0), ("right", -1.0)):
            pose[KP[f"{side}_wrist"], 0] += sign * 0.35 * swing
            pose[KP[f"{side}_elbow"], 0] += sign * 0.15 * swing
            pose[KP[f"{side}_ankle"], 0] -= sign * 0.25 * swing
            pose[KP[f"{side}_knee"], 0] -= sign * 0.12 * swing
        c, sn = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.0]])
        return pose @ Rz.T + np.array([x, y, 0.0])

    def _simulate_ball(self) -> np.ndarray:
        pos = np.array([-2.0, -1.0, 1.0])
        vel = np.array([3.0, 1.5, 4.0])
        g, radius, restitution, sub = 9.81, 0.11, 0.75, 20
        dt = 1.0 / (self.fps * sub)
        out = np.empty((self.n_frames, 3))
        for f in range(self.n_frames):
            out[f] = pos
            for _ in range(sub):
                vel[2] -= g * dt
                pos = pos + vel * dt
                if pos[2] < radius and vel[2] < 0:
                    pos[2], vel[2] = radius, -restitution * vel[2]
                    vel[:2] *= 0.9
        return out

    def ball_position(self, frame: int) -> np.ndarray:
        return self._ball[frame].copy()

    def rng(self, camera_id: str, frame: int) -> np.random.Generator:
        cam_index = list(self.cameras).index(camera_id)
        return np.random.default_rng([self.seed, cam_index, frame])

    def local_track_id(self, camera_id: str, pid: int, frame: int) -> int:
        """Per-camera tracker ID: arbitrary, different in every camera, optionally swapped."""
        cam_index = list(self.cameras).index(camera_id)
        if pid in (1, 2) and frame >= self.swap_ids_at.get(camera_id, 10**9):
            pid = 3 - pid
        return 100 * (cam_index + 1) + 7 * pid

    def background(self, camera_id: str) -> np.ndarray:
        """Dark image with a 1 m ground grid, for readable overlays."""
        cam = self.cameras[camera_id]
        w, h = cam.image_size
        img = np.full((h, w, 3), 34, dtype=np.uint8)
        for k in range(-10, 11):
            for line in (
                np.stack([np.full(40, k), np.linspace(-10, 10, 40), np.zeros(40)], axis=1),
                np.stack([np.linspace(-10, 10, 40), np.full(40, k), np.zeros(40)], axis=1),
            ):
                uv, front = cam.project(line), cam.depth(line) > 0.1
                for i in range(len(line) - 1):
                    if (
                        front[i]
                        and front[i + 1]
                        and np.abs(uv[i]).max() < 1e4
                        and np.abs(uv[i + 1]).max() < 1e4
                    ):
                        cv2.line(
                            img,
                            tuple(int(v) for v in uv[i]),
                            tuple(int(v) for v in uv[i + 1]),
                            (62, 62, 62),
                            1,
                        )
        return img


# ---------------------------------------------------------------------------- fake detectors


class SyntheticPoseTracker:
    """Implements the ``PoseTracker`` protocol from ground truth + noise."""

    def __init__(self, scene: SyntheticScene, camera_id: str):
        self.scene, self.camera_id = scene, camera_id

    def track(self, frame: CameraFrame) -> list[PersonDetection2D]:
        sc, cam = self.scene, self.scene.cameras[self.camera_id]
        w, h = cam.image_size
        rng = sc.rng(self.camera_id, frame.index)
        out = []
        for pid in sc.player_ids:
            X = sc.player_pose(pid, frame.index)
            uv = cam.project(X)
            inside = (
                (cam.depth(X) > 0)
                & (uv[:, 0] >= 0)
                & (uv[:, 0] < w)
                & (uv[:, 1] >= 0)
                & (uv[:, 1] < h)
            )
            keep = inside & (rng.random(len(uv)) >= sc.keypoint_dropout)
            noisy = uv + rng.normal(0.0, sc.noise_px, uv.shape)
            if keep.sum() < 5:
                continue
            vis = noisy[keep]
            bbox = np.array([*(vis.min(axis=0) - 8), *(vis.max(axis=0) + 8)])
            emb = SyntheticScene._unit(np.abs(sc._appearance[pid] + rng.normal(0, 0.03, 16)))
            kp = np.column_stack([noisy, np.where(keep, 0.9, 0.0)])
            out.append(
                PersonDetection2D(
                    self.camera_id,
                    sc.local_track_id(self.camera_id, pid, frame.index),
                    bbox,
                    0.9,
                    kp,
                    emb,
                )
            )
        return out


class SyntheticEquipmentDetector:
    """Implements the ``EquipmentDetector`` protocol: sees the ball unless it is out of frame or 'blurred'."""

    def __init__(self, scene: SyntheticScene, camera_id: str):
        self.scene, self.camera_id = scene, camera_id

    def detect(self, frame: CameraFrame) -> list[EquipmentDetection2D]:
        sc, cam = self.scene, self.scene.cameras[self.camera_id]
        w, h = cam.image_size
        rng = sc.rng(self.camera_id, frame.index + 10_000)
        X = sc.ball_position(frame.index)[None]
        uv = cam.project(X)[0]
        if cam.depth(X)[0] <= 0 or not (0 <= uv[0] < w and 0 <= uv[1] < h):
            return []
        if rng.random() < sc.ball_miss_prob:
            return []
        uv = uv + rng.normal(0.0, sc.noise_px, 2)
        return [
            EquipmentDetection2D(
                self.camera_id,
                BALL_LABEL,
                np.array([uv[0] - 5, uv[1] - 5, uv[0] + 5, uv[1] + 5]),
                0.8,
            )
        ]


class SyntheticFrameSource:
    """Implements the ``FrameSource`` protocol: yields a grid-background image per camera."""

    def __init__(self, scene: SyntheticScene):
        self.scene, self.fps = scene, scene.fps
        self._bg = {cid: scene.background(cid) for cid in scene.cameras}

    def __len__(self) -> int:
        return self.scene.n_frames

    def __iter__(self) -> Iterator[SyncedFrameSet]:
        for i in range(self.scene.n_frames):
            t = i / self.fps
            yield SyncedFrameSet(
                i,
                t,
                {
                    cid: CameraFrame(cid, i, t, self._bg[cid], source_index=i)
                    for cid in self.scene.cameras
                },
            )

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------- scoring


class SyntheticScorer:
    """Compares pipeline output with ground truth: 3D accuracy, ID stability, ball tracking."""

    def __init__(self, scene: SyntheticScene, match_radius_m: float = 0.5):
        self.scene, self.match_radius = scene, match_radius_m
        self._seq: dict[int, list[int | None]] = {pid: [] for pid in scene.player_ids}
        self._kp_err: list[float] = []
        self._ball_err: list[float] = []
        self._ball_frames = 0

    def update(self, r: FrameResult) -> None:
        truth = {pid: self.scene.player_pose(pid, r.frame_index) for pid in self.scene.player_ids}
        troots = {pid: root_position(x) for pid, x in truth.items()}
        matched: dict[int, int] = {}
        for p in r.players:
            root = p.root
            if root is None:
                continue
            pid, d = min(
                ((q, float(np.linalg.norm(root - tr))) for q, tr in troots.items()),
                key=lambda v: v[1],
            )
            if d <= self.match_radius and pid not in matched:
                matched[pid] = p.global_id
                self._kp_err.append(mpjpe(p.keypoints, truth[pid]))
        for pid in self.scene.player_ids:
            self._seq[pid].append(matched.get(pid))

        balls = [e for e in r.equipment if e.label == BALL_LABEL]
        if balls:
            gt = self.scene.ball_position(r.frame_index)
            self._ball_err.append(min(float(np.linalg.norm(e.position - gt)) for e in balls))
        self._ball_frames += 1

    def report(self) -> dict[str, float]:
        tracked = sum(s is not None for seq in self._seq.values() for s in seq)
        total = sum(len(seq) for seq in self._seq.values())
        return {
            "mpjpe_m": float(np.nanmean(self._kp_err)) if self._kp_err else float("nan"),
            "player_detection_rate": tracked / total if total else float("nan"),
            "id_switches": float(count_id_switches(self._seq)),
            "ball_mean_err_m": float(np.mean(self._ball_err)) if self._ball_err else float("nan"),
            "ball_tracked_fraction": len(self._ball_err) / max(self._ball_frames, 1),
        }

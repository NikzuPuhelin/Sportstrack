"""Stage 5: 3D joint angles, angular velocities and linear velocities (m/s).

All derivatives are taken on *filtered* 3D keypoints (One-Euro runs first), because raw
frame-to-frame jitter turns into large velocity spikes under differentiation.
"""

from __future__ import annotations

import numpy as np

from ..config import KinematicsConfig
from ..skeleton import JOINT_ANGLES, KP, NUM_KEYPOINTS
from ..types import Player3D


def joint_angle_deg(a: np.ndarray, vertex: np.ndarray, c: np.ndarray) -> float:
    """Interior angle (degrees, 0-180) at ``vertex`` between rays to ``a`` and ``c``. NaN if undefined."""
    a, vertex, c = (np.asarray(p, dtype=float) for p in (a, vertex, c))
    u, v = a - vertex, c - vertex
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if not (np.isfinite(nu) and np.isfinite(nv)) or nu < 1e-9 or nv < 1e-9:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))))


def compute_joint_angles(keypoints: np.ndarray) -> dict[str, float]:
    """All angles in :data:`sportstrack.skeleton.JOINT_ANGLES` for one (17, 3) skeleton."""
    return {
        name: joint_angle_deg(keypoints[KP[a]], keypoints[KP[b]], keypoints[KP[c]])
        for name, (a, b, c) in JOINT_ANGLES.items()
    }


def compute_joint_angles_2d(keypoints_xyc: np.ndarray) -> dict[str, float]:
    """Image-plane joint angles for one (17, 3) ``x, y, confidence`` detection.

    Only joints whose three keypoints were all detected (confidence > 0) are returned.  These are
    *projected* angles - they depend on the camera's viewpoint - so they are an approximation of
    the true 3D angles that :func:`compute_joint_angles` provides for calibrated rigs.
    """
    kp = np.asarray(keypoints_xyc, dtype=float)
    out: dict[str, float] = {}
    for name, (a, b, c) in JOINT_ANGLES.items():
        ia, ib, ic = KP[a], KP[b], KP[c]
        if min(kp[ia, 2], kp[ib, 2], kp[ic, 2]) > 0:
            out[name] = joint_angle_deg(kp[ia, :2], kp[ib, :2], kp[ic, :2])
    return out


def finite_difference(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Offline derivative along axis 0 with central differences (handles uneven timestamps).

    Prefer this over the online backward difference when post-processing a finished recording.
    """
    return np.gradient(np.asarray(values, dtype=float), np.asarray(times, dtype=float), axis=0)


class KinematicsEngine:
    """Online (causal) kinematics: fills the kinematic fields of each :class:`Player3D` in place."""

    def __init__(self, cfg: KinematicsConfig | None = None):
        self.cfg = cfg or KinematicsConfig()
        self._prev: dict[int, tuple[float, np.ndarray, dict[str, float]]] = {}

    def update(self, player: Player3D, t: float) -> None:
        angles = compute_joint_angles(player.keypoints)
        vel = np.full((NUM_KEYPOINTS, 3), np.nan)
        ang_vel = {name: float("nan") for name in angles}

        prev = self._prev.get(player.global_id)
        if prev is not None:
            t_prev, kp_prev, ang_prev = prev
            dt = t - t_prev
            if 0.0 < dt <= self.cfg.max_gap_s:
                vel = (player.keypoints - kp_prev) / dt  # m/s, NaN-propagating
                ang_vel = {k: (angles[k] - ang_prev[k]) / dt for k in angles}  # deg/s

        player.joint_angles_deg = angles
        player.joint_angular_velocity_dps = ang_vel
        player.keypoint_velocity_mps = vel
        self._prev[player.global_id] = (t, player.keypoints.copy(), angles)

    def prune(self, t: float, max_age_s: float = 10.0) -> None:
        """Drop state for players not seen for a long time (derivatives are already gap-guarded)."""
        for gid in [g for g, (tp, _, _) in self._prev.items() if t - tp > max_age_s]:
            del self._prev[gid]

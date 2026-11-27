"""Constant-velocity Kalman filter for a player's hip-centre position, with per-axis noise.

State ``[x, y, z, vx, vy, vz]``.  Players manoeuvre sideways far more than they move vertically, so
the process noise is set separately for the ground plane and for height.  Measurements may be
anisotropic: a single camera pins the position along the image plane well but says little about the
distance, which is modelled by giving the unreliable axes a large standard deviation.
"""

from __future__ import annotations

import numpy as np


class PlayerKalman:
    def __init__(
        self,
        z0: np.ndarray,
        velocity: np.ndarray | None = None,
        *,
        accel_h: float = 5.0,
        accel_v: float = 2.0,
        pos_std: float = 0.1,
        vel_std: float = 3.0,
    ):
        self.q = np.array([accel_h, accel_h, accel_v]) ** 2
        self.x = np.concatenate(
            [
                np.asarray(z0, float).reshape(3),
                np.zeros(3) if velocity is None else np.asarray(velocity, float).reshape(3),
            ]
        )
        self.P = np.diag([pos_std**2] * 3 + [vel_std**2] * 3)

    def predict(self, dt: float) -> None:
        if dt <= 0:
            return
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        Q = np.zeros((6, 6))
        for a in range(3):
            q = self.q[a]
            Q[a, a] = q * dt**4 / 4
            Q[a, a + 3] = Q[a + 3, a] = q * dt**3 / 2
            Q[a + 3, a + 3] = q * dt**2
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, z: np.ndarray, sigma: np.ndarray | float) -> None:
        """Fuse a position measurement ``z``.

        ``sigma`` is either per-axis standard deviations (m) or a full (3, 3) covariance, for a
        measurement that is accurate in some directions and vague in others.
        """
        s = np.asarray(sigma, float)
        R = s if s.shape == (3, 3) else np.diag(np.broadcast_to(s, (3,)) ** 2)
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z, float).reshape(3) - H @ self.x)
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

    def reset(
        self,
        z: np.ndarray,
        velocity: np.ndarray | None = None,
        *,
        pos_std: float = 0.1,
        vel_std: float = 3.0,
    ) -> None:
        """Re-start the filter at ``z`` (the old state was wrong, not merely noisy)."""
        self.x = np.concatenate(
            [
                np.asarray(z, float).reshape(3),
                np.zeros(3) if velocity is None else np.asarray(velocity, float).reshape(3),
            ]
        )
        self.P = np.diag([pos_std**2] * 3 + [vel_std**2] * 3)

    def damp_velocity(self, dt: float, tau: float) -> None:
        """Bleed off the velocity of a player nobody can see: they do not run straight on forever."""
        if dt <= 0 or tau <= 0:
            return
        k = float(np.exp(-dt / tau))
        D = np.diag([1.0, 1.0, 1.0, k, k, k])
        self.x = D @ self.x
        self.P = D @ self.P @ D

    def limit_speed(self, v_max: float) -> None:
        """Cap the speed estimate (a runaway velocity after a bad update helps nobody)."""
        v = self.x[3:]
        s = float(np.linalg.norm(v))
        if s > v_max:
            self.x[3:] = v * (v_max / s)

    @property
    def position(self) -> np.ndarray:
        return self.x[:3].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.x[3:].copy()

    @property
    def position_std(self) -> float:
        return float(np.sqrt(np.trace(self.P[:3, :3]) / 3.0))

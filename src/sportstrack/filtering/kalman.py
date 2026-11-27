"""Stage 4: constant-velocity 3D Kalman filter for equipment trajectories.

State ``[x, y, z, vx, vy, vz]`` with white-noise acceleration.  ``predict`` alone bridges short
detection gaps (spec: 2-5 frames) - essential for blurred, fast projectiles.

Implemented directly in numpy (about 40 lines) rather than via ``filterpy``: the maths is
standard, and it avoids an unmaintained dependency.  An optional constant ``acceleration`` control
input (gravity) turns it into a ballistic model for free-flying balls, which bridges long
detection gaps much more accurately; rackets and sticks keep ``acceleration=None``.
"""

from __future__ import annotations

import numpy as np


class ConstantVelocityKalman3D:
    def __init__(
        self,
        z0: np.ndarray,
        accel_noise_mps2: float = 30.0,
        meas_noise_m: float = 0.05,
        init_vel_std_mps: float = 10.0,
        acceleration: np.ndarray | None = None,
    ):
        self.a = np.zeros(3) if acceleration is None else np.asarray(acceleration, float).reshape(3)
        self.q = float(accel_noise_mps2) ** 2
        self.R = np.eye(3) * float(meas_noise_m) ** 2
        self.x = np.concatenate([np.asarray(z0, dtype=float).reshape(3), np.zeros(3)])
        self.P = np.diag([meas_noise_m**2] * 3 + [init_vel_std_mps**2] * 3)

    def predict(self, dt: float) -> None:
        if dt <= 0:
            return
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        I3 = np.eye(3)
        Q = self.q * np.block([[I3 * dt**4 / 4, I3 * dt**3 / 2], [I3 * dt**3 / 2, I3 * dt**2]])
        self.x = F @ self.x
        self.x[:3] += 0.5 * self.a * dt**2  # control input: known constant acceleration
        self.x[3:] += self.a * dt
        self.P = F @ self.P @ F.T + Q

    def update(self, z: np.ndarray, R: np.ndarray | float | None = None) -> None:
        """Fuse a position measurement; ``R`` is its (3, 3) covariance or an isotropic sigma (m)."""
        if R is None:
            R = self.R
        elif np.ndim(R) == 0:
            R = np.eye(3) * float(R) ** 2
        H = np.hstack([np.eye(3), np.zeros((3, 3))])
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z, dtype=float).reshape(3) - H @ self.x)
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form, stays symmetric PSD

    def set_state(self, position: np.ndarray, velocity: np.ndarray) -> None:
        self.x = np.concatenate(
            [np.asarray(position, float).reshape(3), np.asarray(velocity, float).reshape(3)]
        )

    @property
    def position(self) -> np.ndarray:
        return self.x[:3].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.x[3:].copy()

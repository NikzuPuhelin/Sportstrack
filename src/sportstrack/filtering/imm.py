"""Interacting-multiple-model Kalman filter for equipment that behaves in different ways.

A football lies still on the grass, is carried by a runner (arm swings, tackles, sudden stops) and
flies through the air (a pure ballistic arc).  No single motion model suits all three: one tuned to
flight sags a resting ball into the ground, one tuned for manoeuvres passes the measurement noise
straight through on a ball that does not move.  The IMM runs one :class:`ConstantVelocityKalman3D`
per behaviour and weighs them by how well each one predicted the latest measurement, so a resting
ball is averaged over many frames while a thrown one is followed within a couple.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .kalman import ConstantVelocityKalman3D

_DT_REF = 1.0 / 30.0  # ``p_stay`` is the chance a behaviour persists over this long


class IMMKalman3D:
    """Drop-in for :class:`ConstantVelocityKalman3D` (``predict`` / ``update`` / ``position`` ...).

    ``models`` is a list of ``(accel_noise_mps2, acceleration_or_None)``.  ``p_stay`` is the chance
    that the behaviour does not change within one 30 Hz frame.
    """

    def __init__(
        self,
        z0: np.ndarray,
        models: Sequence[tuple[float, np.ndarray | None]],
        meas_noise_m: float = 0.05,
        init_vel_std_mps: float = 10.0,
        p_stay: float = 0.95,
    ):
        if not models:
            raise ValueError("need at least one motion model")
        self.filters = [
            ConstantVelocityKalman3D(z0, q, meas_noise_m, init_vel_std_mps, acceleration=a)
            for q, a in models
        ]
        n = len(self.filters)
        self.mu = np.full(n, 1.0 / n)
        self.p_stay = float(p_stay)
        self._elapsed = 0.0
        self.R = self.filters[0].R

    def predict(self, dt: float) -> None:
        """Each behaviour moves on by itself; nothing is mixed until a measurement arrives.

        Coasting through a detection gap therefore keeps extrapolating the behaviour the item was
        last observed to follow (a ball in flight keeps falling) instead of drifting back to a blend.
        """
        if dt <= 0:
            return
        for f in self.filters:
            f.predict(dt)
        self._elapsed += dt

    def update(self, z: np.ndarray, R: np.ndarray | float | None = None) -> None:
        z = np.asarray(z, float).reshape(3)
        n = len(self.filters)
        # the behaviour may have changed since the last measurement: more so the longer ago it was
        steps = max(self._elapsed, _DT_REF) / _DT_REF
        stay = self.p_stay**steps if n > 1 else 1.0
        off = (1.0 - stay) / max(n - 1, 1)
        Pi = np.full((n, n), off)
        np.fill_diagonal(Pi, stay)
        self._elapsed = 0.0
        c = Pi.T @ self.mu
        mix = (Pi * self.mu[:, None]) / np.maximum(c[None, :], 1e-12)  # P(was i | is j)
        xs = np.stack([f.x for f in self.filters])
        Ps = np.stack([f.P for f in self.filters])
        like = np.empty(n)
        for j, f in enumerate(self.filters):
            x0 = (mix[:, j, None] * xs).sum(axis=0)
            dx = xs - x0
            f.x = x0
            f.P = (mix[:, j, None, None] * (Ps + dx[:, :, None] * dx[:, None, :])).sum(axis=0)
            Rm = f.R if R is None else (np.eye(3) * float(R) ** 2 if np.ndim(R) == 0 else R)
            S = f.P[:3, :3] + Rm
            v = z - f.x[:3]
            _, logdet = np.linalg.slogdet(S)
            like[j] = -0.5 * (float(v @ np.linalg.solve(S, v)) + logdet)
            f.update(z, R)
        w = np.exp(like - like.max()) * c
        total = float(w.sum())
        mu = w / total if total > 0 else c
        mu = np.maximum(mu, 1e-3)  # never let a behaviour die for good
        self.mu = mu / mu.sum()

    def set_state(self, position: np.ndarray, velocity: np.ndarray) -> None:
        """Overwrite the estimate (used when the item is known to travel with something else)."""
        for f in self.filters:
            f.set_state(position, velocity)

    def _weights(self) -> np.ndarray:
        """Model weights for the reported state.

        While measurements keep arriving the plain posterior is right.  While the item is *not*
        seen, blending in a 7 % share of "free fall" would sink a ball that lies on the grass, so
        the prediction follows the behaviour it was last observed to follow (sharpened weights).
        """
        if self._elapsed <= 0.0:
            return self.mu
        w = self.mu**4
        return w / w.sum()

    @property
    def position(self) -> np.ndarray:
        return sum(m * f.x[:3] for m, f in zip(self._weights(), self.filters, strict=True))

    @property
    def velocity(self) -> np.ndarray:
        return sum(m * f.x[3:] for m, f in zip(self._weights(), self.filters, strict=True))

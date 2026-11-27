"""Stage 4: One-Euro filtering of skeletal keypoint streams (Casiez et al., CHI 2012).

An adaptive low-pass filter: heavy smoothing when the signal is slow (kills jitter), light
smoothing when it is fast (keeps latency low).  This is applied to 3D keypoints *before* any
derivative is taken, which is what prevents jitter from turning into velocity spikes.

Tuning: raise ``min_cutoff`` for less lag / more jitter, raise ``beta`` to cut lag during fast
motion (kicks, swings).  ``beta`` multiplies the signal's speed, so it depends on the signal's
units: values from the paper (~0.007) are for pixels; for metres use values of order 1-10.
Vectorised over arbitrary array shapes with per-element NaN handling.
"""

from __future__ import annotations

import math

import numpy as np

from ..config import FilterConfig
from ..types import Player3D


def _alpha(dt: np.ndarray, cutoff: np.ndarray | float) -> np.ndarray:
    tau = 1.0 / (2.0 * math.pi * np.asarray(cutoff, dtype=float))
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
        reset_after_s: float | None = 0.5,
    ):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset_after_s = reset_after_s
        self._shape: tuple[int, ...] | None = None

    def reset(self) -> None:
        self._shape = None

    def _init_state(self, n: int) -> None:
        self._x_hat = np.full(n, np.nan)
        self._dx_hat = np.zeros(n)
        self._x_raw = np.full(n, np.nan)
        self._t_prev = np.full(n, np.nan)

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self._shape is None:
            self._shape = x.shape
            self._init_state(x.size)
        elif x.shape != self._shape:
            raise ValueError(f"shape changed from {self._shape} to {x.shape}")
        flat = x.reshape(-1)
        out = np.full(flat.shape, np.nan)

        valid = np.isfinite(flat)
        dt = t - self._t_prev
        filt = valid & np.isfinite(dt) & (dt > 0)
        if self.reset_after_s is not None:
            filt &= dt <= self.reset_after_s
        fresh = valid & ~filt  # first sample, long gap, or non-advancing timestamp

        out[fresh] = flat[fresh]
        self._x_hat[fresh] = flat[fresh]
        self._dx_hat[fresh] = 0.0

        if filt.any():
            d = dt[filt]
            dx = (flat[filt] - self._x_raw[filt]) / d
            a_d = _alpha(d, self.d_cutoff)
            dx_hat = a_d * dx + (1.0 - a_d) * self._dx_hat[filt]
            cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
            a = _alpha(d, cutoff)
            x_hat = a * flat[filt] + (1.0 - a) * self._x_hat[filt]
            out[filt] = x_hat
            self._x_hat[filt], self._dx_hat[filt] = x_hat, dx_hat

        self._x_raw[valid] = flat[valid]
        self._t_prev[valid] = t
        return out.reshape(self._shape)


class SkeletonSmoother:
    """One :class:`OneEuroFilter` per Global Player ID, applied to the (17, 3) keypoint array."""

    def __init__(self, cfg: FilterConfig, forget_after_s: float = 5.0):
        self.cfg = cfg
        self.forget_after_s = forget_after_s
        self._filters: dict[int, OneEuroFilter] = {}
        self._seen: dict[int, float] = {}

    def smooth(self, player: Player3D, t: float) -> None:
        """Replace ``player.keypoints`` in place with the filtered version (raw copy is kept)."""
        gid = player.global_id
        if gid not in self._filters:
            self._filters[gid] = OneEuroFilter(
                self.cfg.one_euro_min_cutoff,
                self.cfg.one_euro_beta,
                self.cfg.one_euro_d_cutoff,
                self.cfg.one_euro_reset_s,
            )
        player.raw_keypoints = player.keypoints.copy()
        player.keypoints = self._filters[gid](player.keypoints, t)
        self._seen[gid] = t

    def prune(self, t: float) -> None:
        for gid in [g for g, ts in self._seen.items() if t - ts > self.forget_after_s]:
            self._filters.pop(gid, None)
            self._seen.pop(gid, None)

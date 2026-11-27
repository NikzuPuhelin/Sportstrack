"""Stage 4: multi-object 3D equipment tracker (Kalman + Hungarian + gap bridging)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..config import FilterConfig
from ..types import Equipment3D, EquipmentObservation3D
from .kalman import ConstantVelocityKalman3D

_BIG = 1e9


@dataclass
class _Track:
    track_id: int
    label: str
    kf: ConstantVelocityKalman3D
    last_t: float
    score: float
    hits: int = 1
    misses: int = 0
    observed: bool = True


class EquipmentTracker3D:
    """Call :meth:`update` once per frame - even with no observations, so tracks can coast.

    * Tracks are predicted forward to the frame time, matched to same-label observations by
      Euclidean distance (gate ``tracker_gate_m``), and updated.
    * Unmatched tracks coast on the Kalman prediction for up to ``max_gap_frames`` frames
      (reported with ``observed=False``), then die.
    * A new track must be seen ``confirm_hits`` times before it is reported, and a tentative
      track dies on its first miss; this suppresses one-frame false detections.
    """

    def __init__(self, cfg: FilterConfig):
        self.cfg = cfg
        self._tracks: list[_Track] = []
        self._next_id = 1

    def _acceleration(self, label: str) -> np.ndarray | None:
        if label in self.cfg.ballistic_labels and self.cfg.gravity_mps2 > 0:
            return np.array([0.0, 0.0, -self.cfg.gravity_mps2])  # world frame is Z-up
        return None

    def update(self, observations: Sequence[EquipmentObservation3D], t: float) -> list[Equipment3D]:
        cfg = self.cfg
        for tr in self._tracks:
            tr.kf.predict(t - tr.last_t)
            tr.last_t = t

        matched_tracks: set[int] = set()
        matched_obs: set[int] = set()
        for label in sorted({tr.label for tr in self._tracks} & {o.label for o in observations}):
            ti = [i for i, tr in enumerate(self._tracks) if tr.label == label]
            oi = [i for i, o in enumerate(observations) if o.label == label]
            cost = np.array(
                [
                    [
                        np.linalg.norm(self._tracks[a].kf.position - observations[b].position)
                        for b in oi
                    ]
                    for a in ti
                ]
            )
            cost = np.where(cost <= cfg.tracker_gate_m, cost, _BIG)
            for r, c in zip(*linear_sum_assignment(cost), strict=True):
                if cost[r, c] < _BIG:
                    tr = self._tracks[ti[r]]
                    tr.kf.update(observations[oi[c]].position)
                    tr.hits, tr.misses, tr.observed = tr.hits + 1, 0, True
                    tr.score = observations[oi[c]].score
                    matched_tracks.add(ti[r])
                    matched_obs.add(oi[c])

        survivors: list[_Track] = []
        for i, tr in enumerate(self._tracks):
            if i not in matched_tracks:
                tr.misses += 1
                tr.observed = False
                if tr.hits < cfg.confirm_hits or tr.misses > cfg.max_gap_frames:
                    continue  # tentative track missed, or gap too long
            survivors.append(tr)
        self._tracks = survivors

        for j, obs in enumerate(observations):
            if j not in matched_obs:
                self._tracks.append(
                    _Track(
                        self._next_id,
                        obs.label,
                        ConstantVelocityKalman3D(
                            obs.position,
                            cfg.kalman_accel_noise_mps2,
                            cfg.kalman_meas_noise_m,
                            acceleration=self._acceleration(obs.label),
                        ),
                        last_t=t,
                        score=obs.score,
                    )
                )
                self._next_id += 1

        return [
            Equipment3D(
                tr.track_id, tr.label, tr.kf.position, tr.kf.velocity, tr.observed, tr.score
            )
            for tr in self._tracks
            if tr.hits >= cfg.confirm_hits
        ]

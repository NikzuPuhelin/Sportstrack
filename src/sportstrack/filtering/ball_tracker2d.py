"""Image-space tracking of a small, fast object (the ball) in single-camera footage.

A broadcast ball detector is sparse and noisy: the ball is a few pixels wide, motion-blurred,
hidden in hands and bodies, and the detector also fires on helmets, gloves, shoes and yard
markers.  This tracker links the per-frame detections into tracks (constant-velocity Kalman filter
+ Hungarian assignment with a gate that grows with speed and with the time since the last
sighting), keeps a track alive through short gaps (reported as *predicted*), and names the most
convincing track the **primary** ball.

What makes a sighting convincing is where it is: a detection inside a person's box, or within
``body_kp_dist`` body heights of one of their confident pose keypoints, is far more likely a glove,
helmet or boot than the ball, so it counts for little (``body_weight``) and a track is only reported
once it has been seen *free of the bodies* ``min_free_hits`` times.  The price: a ball that is held
or carried is not reported - it cannot be told from the hands that hold it.  A track with few
sightings is not extrapolated for long (``coast_frames_per_hit``) and one that drifts out of the
picture is dropped.

It works in pixels, so a panning camera simply shows up as ball motion - a constant-velocity model
absorbs a steady pan; an abrupt cut starts a new track (call :meth:`reset` at a cut).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..types import Ball2D, EquipmentDetection2D, PersonDetection2D

_BIG = 1e9


@dataclass
class BallTrackerConfig:
    """Parameters of :class:`BallTracker2D` (pixels and seconds)."""

    min_score: float = 0.05  # detections below this are ignored
    gate_px: float = 45.0  # base gate: how far from the prediction a detection may be
    gate_speed_factor: float = 1.5  # ... plus this many frames of travel at the current speed
    max_speed_px_s: float = (
        4000.0  # no ball is faster than this in the picture: a bigger jump is a new ball
    )
    max_gap_s: float = 0.4  # a track survives this long without a sighting (reported as predicted)
    confirm_hits: int = 3  # sightings before a new track is reported
    meas_noise_px: float = 4.0  # detection centre noise
    accel_noise_px_s2: float = 6000.0  # how suddenly the ball changes velocity in the picture
    max_box_aspect: float = 3.0  # a ball box is roughly square: reject long thin boxes
    min_box_px: float = 3.0  # ... and has some size
    max_box_px: float = 100.0  # ... but is small (a close-up football is 60-90 px long)
    dup_px: float = 6.0  # two boxes of one frame closer than this are one object (best kept)
    # Bodies: a sighting inside a person's box (grown by ``box_margin`` body heights) or this close
    # (in body heights) to one of their confident keypoints is probably a glove, helmet or boot.
    # ``body_kp_dist: 0`` switches the idea off.
    body_kp_dist: float = 0.12
    box_margin: float = 0.03
    body_weight: float = 0.15  # how much such a sighting counts as evidence for a ball
    min_free_hits: int = 3  # sightings away from every body before a track is reported
    # Choosing the primary ball: evidence (sum of scores, bodies discounted) fading with the time
    # since the last sighting; the current primary keeps the job unless beaten by this factor.
    quality_tau_s: float = 0.35
    primary_hysteresis: float = 1.5
    # A track is carried through at most this many unseen frames per sighting it has earned (a
    # ball seen 4 times is not extrapolated for half a second), and never longer than max_gap_s.
    coast_frames_per_hit: float = 0.8
    leave_margin_px: float = 30.0  # a track predicted this far outside the picture is dropped

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class _Track:
    id: int
    x: np.ndarray  # [cx, cy, vx, vy]
    P: np.ndarray
    box_wh: np.ndarray
    score: float
    last_t: float
    last_seen_t: float
    hits: int = 1
    free_hits: int = 0
    misses: int = 0
    evidence: float = 0.0
    observed: bool = True
    history: list[tuple[float, float]] = field(default_factory=list)


class BallTracker2D:
    def __init__(
        self, cfg: BallTrackerConfig | None = None, image_size: tuple[int, int] | None = None
    ):
        self.cfg = cfg or BallTrackerConfig()
        self.image_size = image_size  # (width, height); None = tracks may go anywhere
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._primary_id: int | None = None

    def reset(self) -> None:
        """Forget every track (a cut in the broadcast: nothing carries over)."""
        self._tracks = []
        self._primary_id = None

    # ------------------------------------------------------------------ filter
    def _predict(self, tr: _Track, t: float) -> None:
        dt = max(t - tr.last_t, 0.0)
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.cfg.accel_noise_px_s2**2
        Q = np.zeros((4, 4))
        for a in (0, 1):
            Q[a, a] = q * dt**4 / 4
            Q[a, a + 2] = Q[a + 2, a] = q * dt**3 / 2
            Q[a + 2, a + 2] = q * dt**2
        tr.x = F @ tr.x
        tr.P = F @ tr.P @ F.T + Q
        tr.last_t = t

    def _update(self, tr: _Track, z: np.ndarray) -> None:
        H = np.zeros((2, 4))
        H[0, 0] = H[1, 1] = 1.0
        R = np.eye(2) * self.cfg.meas_noise_px**2
        S = H @ tr.P @ H.T + R
        K = tr.P @ H.T @ np.linalg.inv(S)
        tr.x = tr.x + K @ (z - H @ tr.x)
        I_KH = np.eye(4) - K @ H
        tr.P = I_KH @ tr.P @ I_KH.T + K @ R @ K.T

    def _plausible(self, d: EquipmentDetection2D) -> bool:
        cfg = self.cfg
        if d.score < cfg.min_score:
            return False
        w, h = float(d.bbox_xyxy[2] - d.bbox_xyxy[0]), float(d.bbox_xyxy[3] - d.bbox_xyxy[1])
        if w < cfg.min_box_px or h < cfg.min_box_px or max(w, h) > cfg.max_box_px:
            return False
        return max(w, h) / max(min(w, h), 1e-6) <= cfg.max_box_aspect

    def _dedupe(self, dets: list[EquipmentDetection2D]) -> list[EquipmentDetection2D]:
        """One detector often boxes the same blob twice (two sizes); keep the better box."""
        kept: list[EquipmentDetection2D] = []
        for d in sorted(dets, key=lambda d: -d.score):
            c = d.center
            if all(
                math.hypot(c[0] - k.center[0], c[1] - k.center[1]) > self.cfg.dup_px for k in kept
            ):
                kept.append(d)
        return kept

    def body_distance(self, center: np.ndarray, people: Sequence[PersonDetection2D]) -> float:
        """How far ``center`` is from the nearest person, in body heights: 0 inside a person's
        box (grown by ``box_margin``), else the distance to the box or to the nearest confident
        keypoint, whichever is less."""
        best = math.inf
        m = self.cfg.box_margin
        for p in people:
            x1, y1, x2, y2 = (float(v) for v in p.bbox_xyxy)
            h = max(y2 - y1, 1.0)
            dx = max(x1 - m * h - center[0], 0.0, center[0] - (x2 + m * h))
            dy = max(y1 - m * h - center[1], 0.0, center[1] - (y2 + m * h))
            d = math.hypot(dx, dy) / h
            ok = p.keypoints[:, 2] > 0
            if ok.any():
                kp = float(
                    np.hypot(p.keypoints[ok, 0] - center[0], p.keypoints[ok, 1] - center[1]).min()
                )
                d = min(d, kp / h)
            best = min(best, d)
        return best

    def _left_the_picture(self, tr: _Track) -> bool:
        if self.image_size is None:
            return False
        w, h = self.image_size
        m = self.cfg.leave_margin_px
        return not (-m <= tr.x[0] <= w + m and -m <= tr.x[1] <= h + m)

    # ------------------------------------------------------------------ one frame
    def update(
        self,
        detections: Sequence[EquipmentDetection2D],
        t: float,
        people: Sequence[PersonDetection2D] = (),
    ) -> list[Ball2D]:
        """Feed one frame's ball detections (``sports ball`` only) and the people of the same
        frame; returns the reported tracks (the best one flagged ``primary``)."""
        cfg = self.cfg
        dets = self._dedupe([d for d in detections if self._plausible(d)])
        on_body = [
            cfg.body_kp_dist > 0 and self.body_distance(d.center, people) < cfg.body_kp_dist
            for d in dets
        ]
        weight = [cfg.body_weight if b else 1.0 for b in on_body]
        for tr in self._tracks:
            self._predict(tr, t)

        matched_t: set[int] = set()
        matched_d: set[int] = set()
        if self._tracks and dets:
            cost = np.full((len(self._tracks), len(dets)), _BIG)
            for i, tr in enumerate(self._tracks):
                speed = float(np.hypot(tr.x[2], tr.x[3]))
                dt = max(t - tr.last_seen_t, 1e-3)
                gate = cfg.gate_px + cfg.gate_speed_factor * speed * min(dt, 0.25)
                for j, d in enumerate(dets):
                    c = d.center
                    dist = float(np.hypot(c[0] - tr.x[0], c[1] - tr.x[1]))
                    jump = float(np.hypot(c[0] - tr.x[0], c[1] - tr.x[1])) / dt
                    if dist <= gate and jump <= cfg.max_speed_px_s:
                        cost[i, j] = dist - 20.0 * d.score * weight[j]  # near, and convincing
            for i, j in zip(*linear_sum_assignment(cost), strict=True):
                if cost[i, j] < _BIG:
                    tr = self._tracks[i]
                    d = dets[j]
                    self._update(tr, np.asarray(d.center, float))
                    tr.hits += 1
                    tr.free_hits += 0 if on_body[j] else 1
                    tr.misses = 0
                    tr.observed = True
                    tr.last_seen_t = t
                    tr.score = d.score
                    tr.evidence += d.score * weight[j]
                    tr.box_wh = np.array(
                        [d.bbox_xyxy[2] - d.bbox_xyxy[0], d.bbox_xyxy[3] - d.bbox_xyxy[1]]
                    )
                    tr.history.append((float(tr.x[0]), float(tr.x[1])))
                    matched_t.add(i)
                    matched_d.add(j)

        survivors: list[_Track] = []
        for i, tr in enumerate(self._tracks):
            if i not in matched_t:
                tr.misses += 1
                tr.observed = False
                if tr.hits < cfg.confirm_hits and tr.misses > 1:
                    continue  # a tentative track that is not confirmed at once dies
                if t - tr.last_seen_t > cfg.max_gap_s:
                    continue
                if tr.misses > max(1.0, cfg.coast_frames_per_hit * tr.hits):
                    continue  # too few sightings to be trusted this far on its own
            if self._left_the_picture(tr):
                continue
            survivors.append(tr)
        self._tracks = survivors

        for j, d in enumerate(dets):
            if j not in matched_d:
                c = np.asarray(d.center, float)
                P = np.diag([cfg.meas_noise_px**2] * 2 + [(0.5 * cfg.max_speed_px_s) ** 2] * 2)
                self._tracks.append(
                    _Track(
                        self._next_id,
                        np.array([c[0], c[1], 0.0, 0.0]),
                        P,
                        np.array(
                            [d.bbox_xyxy[2] - d.bbox_xyxy[0], d.bbox_xyxy[3] - d.bbox_xyxy[1]]
                        ),
                        d.score,
                        t,
                        t,
                        free_hits=0 if on_body[j] else 1,
                        evidence=d.score * weight[j],
                        history=[(float(c[0]), float(c[1]))],
                    )
                )
                self._next_id += 1

        reported = [
            tr
            for tr in self._tracks
            if tr.hits >= cfg.confirm_hits and tr.free_hits >= cfg.min_free_hits
        ]
        if not reported:
            self._primary_id = None
            return []
        best = max(reported, key=lambda tr: self._quality(tr, t))
        self._primary_id = best.id
        out = [self._state(tr) for tr in reported]
        for ball in out:
            ball.primary = ball.track_id == best.id
        return out

    def _quality(self, tr: _Track, t: float) -> float:
        fade = math.exp(-max(t - tr.last_seen_t, 0.0) / self.cfg.quality_tau_s)
        bonus = self.cfg.primary_hysteresis if tr.id == self._primary_id else 1.0
        return tr.evidence * fade * bonus

    @staticmethod
    def _state(tr: _Track) -> Ball2D:
        c = tr.x[:2].copy()
        half = tr.box_wh / 2.0
        return Ball2D(
            track_id=tr.id,
            center=c,
            bbox_xyxy=np.array([c[0] - half[0], c[1] - half[1], c[0] + half[0], c[1] + half[1]]),
            score=tr.score if tr.observed else 0.0,
            observed=tr.observed,
            velocity=tr.x[2:].copy(),
            hits=tr.hits,
        )

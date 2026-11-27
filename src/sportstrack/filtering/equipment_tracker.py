"""Stage 4: multi-object 3D equipment tracker (Kalman + Hungarian + gap bridging + carry hold)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..config import FilterConfig
from ..types import Equipment3D, EquipmentObservation3D, Player3D
from .imm import IMMKalman3D
from .kalman import ConstantVelocityKalman3D

_BIG = 1e9


@dataclass
class _Track:
    track_id: int
    label: str
    kf: ConstantVelocityKalman3D | IMMKalman3D
    last_t: float
    score: float
    hits: int = 1
    misses: int = 0
    observed: bool = True
    last_seen_t: float = 0.0
    holder: int | None = None  # player it is assumed to be hidden with
    holder_offset: np.ndarray | None = None
    last_obs_pos: np.ndarray | None = None  # where it was last actually seen
    proximity: dict[int, float] = field(default_factory=dict)  # recent closeness to each player


def _root_velocity(p: Player3D) -> np.ndarray:
    v = p.root_velocity_mps
    return np.zeros(3) if v is None or not np.isfinite(v).all() else np.asarray(v, float)


class EquipmentTracker3D:
    """Call :meth:`update` once per frame - even with no observations, so tracks can coast.

    * Tracks are predicted forward to the frame time, matched to same-label observations by
      Euclidean distance (gate ``tracker_gate_m``), and updated.
    * Unmatched tracks coast on the Kalman prediction for up to ``max_gap_frames`` frames
      (reported with ``observed=False``), then die.
    * **Carry hold.**  A ball that disappears while it was right next to - and moving with - a
      player is almost certainly in their hands or under the pile.  Such a track is bound to that
      player and follows them (for up to ``carry_hold_s``), with a re-acquisition gate that widens
      the longer it stays hidden, so it keeps its ID through a tackle instead of being reborn.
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

    def _make_filter(self, label: str, z0: np.ndarray) -> ConstantVelocityKalman3D | IMMKalman3D:
        cfg, g = self.cfg, self._acceleration(label)
        if not cfg.imm:
            return ConstantVelocityKalman3D(
                z0, cfg.kalman_accel_noise_mps2, cfg.kalman_meas_noise_m, acceleration=g
            )
        models: list[tuple[float, np.ndarray | None]] = [
            (cfg.kalman_accel_noise_rest_mps2, None),
            (cfg.kalman_accel_noise_mps2, None),
        ]
        if g is not None:
            models.append((cfg.kalman_accel_noise_flight_mps2, g))
        return IMMKalman3D(z0, models, cfg.kalman_meas_noise_m, p_stay=cfg.imm_p_stay)

    # ------------------------------------------------------------------ carry hold
    def _note_proximity(self, tr: _Track, players: Sequence[Player3D]) -> None:
        """Remember which player an observed item has been moving with."""
        cfg = self.cfg
        pos, vel = tr.kf.position, tr.kf.velocity
        for pid in list(tr.proximity):
            tr.proximity[pid] *= 0.8
            if tr.proximity[pid] < 0.02:
                del tr.proximity[pid]
        for p in players:
            root = p.root
            if root is None or not np.isfinite(root).all():
                continue
            d = float(np.hypot(pos[0] - root[0], pos[1] - root[1]))
            if d >= cfg.carry_radius_m or not -1.2 < pos[2] - root[2] < 1.6:
                continue
            if np.linalg.norm(vel - _root_velocity(p)) > cfg.carry_rel_speed_mps:
                continue
            tr.proximity[p.global_id] = tr.proximity.get(p.global_id, 0.0) + 0.2 * (
                1.0 - d / cfg.carry_radius_m
            )

    def _bind(self, tr: _Track, players: Sequence[Player3D]) -> None:
        by_id = {p.global_id: p for p in players}
        best = max(
            (pid for pid in tr.proximity if pid in by_id),
            key=lambda pid: tr.proximity[pid],
            default=None,
        )
        if best is None or tr.proximity[best] < 0.1:
            return
        root = by_id[best].root
        if root is None or not np.isfinite(root).all():
            return
        tr.holder, tr.holder_offset = best, tr.kf.position - root

    @staticmethod
    def _follow_holder(tr: _Track, by_id: dict[int, Player3D]) -> None:
        p = by_id.get(tr.holder) if tr.holder is not None else None
        root = None if p is None else p.root
        if p is None or root is None or not np.isfinite(root).all():
            tr.holder = tr.holder_offset = None  # nobody left to follow: coast on
            return
        tr.kf.set_state(root + tr.holder_offset, _root_velocity(p))

    def _stitch(self, t: float) -> None:
        """A track that has just been confirmed continues a lost one when running its own motion
        backwards leads to where the lost one was last seen.

        That is a thrown ball that moved too far between two frames to be matched (a slow
        pipeline, dropped frames) or a fumble that squirts out of a pile: without this it would be
        reborn under a new ID while the old track sat frozen as a ghost.
        """
        cfg = self.cfg
        if cfg.confirm_hits < 2:
            return
        newly = [tr for tr in self._tracks if tr.observed and tr.hits == cfg.confirm_hits]
        for new in newly:
            best: tuple[float, _Track] | None = None
            for old in self._tracks:
                if (
                    old is new
                    or old.observed
                    or old.label != new.label
                    or old.hits < cfg.confirm_hits
                    or old.last_obs_pos is None
                ):
                    continue
                dt = t - old.last_seen_t
                if not 0.0 < dt <= max(cfg.carry_hold_s, cfg.rest_hold_s):
                    continue
                back = new.kf.position - new.kf.velocity * dt
                tol = 2.0 * cfg.tracker_gate_m + 0.5 * cfg.gravity_mps2 * min(dt, 1.0) ** 2
                d = float(np.linalg.norm(back - old.last_obs_pos))
                if d <= tol and (best is None or d < best[0]):
                    best = (d, old)
            if best is not None:
                old = best[1]
                old.kf, old.misses, old.observed = new.kf, 0, True
                old.hits += new.hits
                old.score, old.last_seen_t, old.last_obs_pos = (
                    new.score,
                    new.last_seen_t,
                    new.last_obs_pos,
                )
                old.holder = old.holder_offset = None
                old.proximity = new.proximity
                self._tracks.remove(new)

    # ------------------------------------------------------------------ update
    def update(
        self,
        observations: Sequence[EquipmentObservation3D],
        t: float,
        players: Sequence[Player3D] = (),
    ) -> list[Equipment3D]:
        cfg = self.cfg
        by_id = {p.global_id: p for p in players}
        for tr in self._tracks:
            tr.kf.predict(t - tr.last_t)
            tr.last_t = t
            if tr.holder is not None:
                self._follow_holder(tr, by_id)

        def gate(tr: _Track) -> float:
            age = t - tr.last_seen_t
            # time beyond one frame at the rate the base gate was tuned for (30 fps): the longer an
            # item has been out of sight (frames dropped, a slow pipeline) the further it may be
            extra = max(0.0, age - 1.0 / 30.0)
            reach = cfg.equipment_max_speed_mps * extra
            if tr.holder is not None:  # around the holder - but a release can fling it far away
                return min(cfg.carry_gate_m + 0.5 * reach, 8.0)
            if tr.hits < cfg.confirm_hits:  # no velocity yet: allow any plausible travel
                return cfg.tracker_gate_m + min(0.5 * reach, 4.0)
            return cfg.tracker_gate_m + min(
                0.3 * float(np.linalg.norm(tr.kf.velocity)) * extra, 4.0
            )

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
            gates = np.array([gate(self._tracks[a]) for a in ti])[:, None]
            cost = np.where(cost <= gates, cost, _BIG)
            for r, c in zip(*linear_sum_assignment(cost), strict=True):
                if cost[r, c] < _BIG:
                    tr = self._tracks[ti[r]]
                    obs = observations[oi[c]]
                    tr.kf.update(obs.position, obs.cov)
                    tr.hits, tr.misses, tr.observed = tr.hits + 1, 0, True
                    tr.score, tr.last_seen_t = obs.score, t
                    tr.last_obs_pos = np.asarray(obs.position, float).copy()
                    tr.holder = tr.holder_offset = None
                    self._note_proximity(tr, players)
                    matched_tracks.add(ti[r])
                    matched_obs.add(oi[c])

        survivors: list[_Track] = []
        for i, tr in enumerate(self._tracks):
            if i not in matched_tracks:
                tr.misses += 1
                tr.observed = False
                if tr.hits < cfg.confirm_hits:
                    continue  # tentative track missed
                if tr.misses == 1 and tr.holder is None:
                    self._bind(tr, players)
                    if tr.holder is not None:
                        self._follow_holder(tr, by_id)
                hold = tr.holder is not None and (t - tr.last_seen_t) <= cfg.carry_hold_s
                resting = (
                    tr.holder is None
                    and tr.hits >= cfg.rest_min_hits
                    and float(np.linalg.norm(tr.kf.velocity)) < cfg.rest_speed_mps
                    and (t - tr.last_seen_t) <= cfg.rest_hold_s
                )
                if tr.misses > cfg.max_gap_frames and not (hold or resting):
                    continue  # gap too long
            survivors.append(tr)
        self._tracks = survivors

        for j, obs in enumerate(observations):
            if j not in matched_obs:
                tr = _Track(
                    self._next_id,
                    obs.label,
                    self._make_filter(obs.label, obs.position),
                    last_t=t,
                    score=obs.score,
                    last_seen_t=t,
                    last_obs_pos=np.asarray(obs.position, float).copy(),
                )
                self._note_proximity(tr, players)
                self._tracks.append(tr)
                self._next_id += 1

        self._stitch(t)

        return [
            Equipment3D(
                tr.track_id,
                tr.label,
                tr.kf.position,
                tr.kf.velocity,
                tr.observed,
                tr.score,
                held_by=None if tr.observed else tr.holder,
            )
            for tr in self._tracks
            if tr.hits >= cfg.confirm_hits
        ]

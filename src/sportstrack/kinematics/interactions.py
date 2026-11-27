"""Stage 5: player-to-equipment association in 3D.

Spec: evaluate 3D Euclidean distances between equipment position vectors and player
wrist/ankle keypoints to detect possession, strikes and releases.

Events
------
POSSESSION_START / POSSESSION_END   equipment within ``possession_radius_m`` of a contact
                                    keypoint for ``possession_min_frames`` (with hysteresis on exit)
STRIKE                              abrupt velocity change of the equipment while a player's
                                    contact keypoint is within ``strike_radius_m``
RELEASE                             a holder lets go while the equipment is moving fast
                                    (pass / throw / kick)

STRIKE and RELEASE are not mutually exclusive: a kick or a hard throw produces an impulsive
velocity change near the player *and* ends possession, so both events can fire.

This is a deliberately simple, explainable state machine.  Thresholds are sport-specific
(a tennis ball struck by a racket vs. a ball held in two hands); expect to tune
:class:`InteractionConfig` per sport and, later, to add sport profiles.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from ..config import InteractionConfig
from ..skeleton import CONTACT_KEYPOINTS, KP
from ..types import Equipment3D, EventType, InteractionEvent, Player3D


class _Nearest(NamedTuple):
    player_id: int
    keypoint: str
    distance: float


@dataclass
class _EquipmentState:
    holder: int | None = None
    holder_kp: str = ""
    candidate: int | None = None
    candidate_frames: int = 0
    velocities: deque = field(default_factory=deque)
    last_strike_t: float = -1e9


class InteractionDetector:
    def __init__(self, cfg: InteractionConfig | None = None):
        self.cfg = cfg or InteractionConfig()
        self._state: dict[int, _EquipmentState] = {}
        self._contact_idx = [KP[n] for n in CONTACT_KEYPOINTS]

    def _nearest(self, position: np.ndarray, players: Sequence[Player3D]) -> _Nearest | None:
        best: _Nearest | None = None
        for p in players:
            pts = p.keypoints[self._contact_idx]
            d = np.linalg.norm(pts - position, axis=1)
            d = np.where(np.isfinite(d), d, np.inf)
            k = int(np.argmin(d))
            if np.isfinite(d[k]) and (best is None or d[k] < best.distance):
                best = _Nearest(p.global_id, CONTACT_KEYPOINTS[k], float(d[k]))
        return best

    def update(
        self,
        players: Sequence[Player3D],
        equipment: Sequence[Equipment3D],
        frame_index: int,
        t: float,
    ) -> list[InteractionEvent]:
        cfg = self.cfg
        events: list[InteractionEvent] = []

        def emit(kind: EventType, eq: Equipment3D, pid: int, kp: str, dist: float) -> None:
            events.append(
                InteractionEvent(kind, frame_index, t, pid, eq.track_id, kp, dist, eq.speed_mps)
            )

        live = {eq.track_id for eq in equipment}
        for stale in [k for k in self._state if k not in live]:
            del self._state[stale]

        for eq in equipment:
            st = self._state.setdefault(
                eq.track_id,
                _EquipmentState(velocities=deque(maxlen=cfg.strike_lookback_frames + 1)),
            )
            near = self._nearest(eq.position, players)

            # --- possession -------------------------------------------------------------
            if near is not None and near.distance <= cfg.possession_radius_m:
                if st.candidate == near.player_id:
                    st.candidate_frames += 1
                else:
                    st.candidate, st.candidate_frames = near.player_id, 1
                if st.candidate_frames >= cfg.possession_min_frames and st.holder != near.player_id:
                    if st.holder is not None:
                        emit(EventType.POSSESSION_END, eq, st.holder, st.holder_kp, near.distance)
                    st.holder, st.holder_kp = near.player_id, near.keypoint
                    emit(
                        EventType.POSSESSION_START, eq, near.player_id, near.keypoint, near.distance
                    )
            else:
                st.candidate, st.candidate_frames = None, 0
                far = (
                    near is None or near.distance > cfg.possession_radius_m * cfg.release_hysteresis
                )
                if st.holder is not None and far:
                    dist = near.distance if near else float("inf")
                    emit(EventType.POSSESSION_END, eq, st.holder, st.holder_kp, dist)
                    if eq.speed_mps >= cfg.release_min_speed_mps:
                        emit(EventType.RELEASE, eq, st.holder, st.holder_kp, dist)
                    st.holder, st.holder_kp = None, ""

            # --- strike -----------------------------------------------------------------
            st.velocities.append(eq.velocity.copy())
            if (
                len(st.velocities) == st.velocities.maxlen
                and near is not None
                and near.distance <= cfg.strike_radius_m
                and t - st.last_strike_t >= cfg.strike_cooldown_s
            ):
                dv = float(np.linalg.norm(st.velocities[-1] - st.velocities[0]))
                if dv >= cfg.strike_delta_v_mps:
                    st.last_strike_t = t
                    emit(EventType.STRIKE, eq, near.player_id, near.keypoint, near.distance)
        return events

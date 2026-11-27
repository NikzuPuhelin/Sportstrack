"""Stage 4: cross-camera association and Global Player ID assignment.

``progressive_associate`` builds clusters (one detection per camera at most) by matching each
camera against the clusters found so far with the Hungarian algorithm.  ``GlobalIdManager`` then
keeps IDs stable over time, which is where Re-ID and geometry earn their keep: a local tracker
may swap or reset IDs during contact or occlusion, but the 3D position and appearance remain.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import TypeVar

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..config import FusionConfig
from ..types import PersonDetection2D

T = TypeVar("T")
_BIG = 1e9


def progressive_associate(
    items_by_cam: Mapping[str, Sequence[T]],
    pair_cost: Callable[[str, T, str, T], float],
) -> list[dict[str, T]]:
    """Group detections of the same physical object across cameras.

    ``pair_cost`` returns a finite cost for a plausible pairing and ``inf`` to veto it.  A
    candidate's cost against an existing cluster is the mean of its finite pairwise costs.
    """
    clusters: list[dict[str, T]] = []
    for cam, items in items_by_cam.items():
        if not items:
            continue
        if not clusters:
            clusters = [{cam: it} for it in items]
            continue
        cost = np.full((len(items), len(clusters)), _BIG)
        for i, it in enumerate(items):
            for j, cluster in enumerate(clusters):
                pair = [pair_cost(cam, it, c2, i2) for c2, i2 in cluster.items()]
                finite = [c for c in pair if math.isfinite(c)]
                if finite:
                    cost[i, j] = float(np.mean(finite))
        rows, cols = linear_sum_assignment(cost)
        matched = set()
        for r, c in zip(rows, cols, strict=True):
            if cost[r, c] < _BIG:
                clusters[c][cam] = items[r]
                matched.add(r)
        clusters.extend({cam: items[i]} for i in range(len(items)) if i not in matched)
    return clusters


class GlobalIdManager:
    """Assigns persistent Global Player IDs to per-frame clusters.

    Resolution order for each cluster:
      1. *Tracker votes*: members' (camera, local_track_id) pairs seen earlier vote for a global
         ID - but only if that ID's last 3D position is plausible (gating catches local-tracker ID
         swaps during crossovers, where the vote is geometrically impossible).
      2. *Spatial re-attachment*: otherwise attach the nearest recently-seen, unclaimed ID within
         ``id_match_dist_m + id_max_speed_mps * age`` (recovers from tracker resets / occlusion).
      3. *New ID*.
    """

    def __init__(self, cfg: FusionConfig):
        self.cfg = cfg
        self._next_id = 1
        self._track_map: dict[tuple[str, int], int] = {}
        self._last: dict[int, tuple[float, np.ndarray]] = {}  # gid -> (time, root xyz)

    def _gate(self, age_s: float, base_m: float | None = None) -> float:
        base = self.cfg.id_match_dist_m if base_m is None else base_m
        return base + self.cfg.id_max_speed_mps * max(age_s, 0.0)

    def _plausible(self, gid: int, root: np.ndarray | None, t: float) -> bool:
        """Votes use a tighter gate than re-attachment: a swapped local ID implies a jump to
        *another* player's position, which is typically a metre or more away."""
        if root is None or gid not in self._last:
            return True
        t_last, p_last = self._last[gid]
        return float(np.linalg.norm(root - p_last)) <= self._gate(
            t - t_last, self.cfg.id_vote_dist_m
        )

    def assign(
        self,
        clusters: Sequence[Mapping[str, PersonDetection2D]],
        roots: Sequence[np.ndarray | None],
        t: float,
    ) -> list[int]:
        n = len(clusters)
        result: list[int | None] = [None] * n
        taken: set[int] = set()

        # 1. tracker votes
        votes: list[tuple[int, int, int]] = []
        for i, cluster in enumerate(clusters):
            tally: Counter[int] = Counter()
            for cam, det in cluster.items():
                if det.local_track_id < 0:
                    continue
                gid = self._track_map.get((cam, det.local_track_id))
                if gid is not None and self._plausible(gid, roots[i], t):
                    tally[gid] += 1
            votes.extend((count, i, gid) for gid, count in tally.items())
        for _count, i, gid in sorted(votes, key=lambda v: -v[0]):
            if result[i] is None and gid not in taken:
                result[i] = gid
                taken.add(gid)

        # 2. spatial re-attachment (greedy by distance)
        candidates: list[tuple[float, int, int]] = []
        for i in range(n):
            if result[i] is not None or roots[i] is None:
                continue
            for gid, (t_last, p_last) in self._last.items():
                age = t - t_last
                if gid in taken or age > self.cfg.id_max_age_s:
                    continue
                d = float(np.linalg.norm(roots[i] - p_last))
                if d <= self._gate(age):
                    candidates.append((d, i, gid))
        for _d, i, gid in sorted(candidates):
            if result[i] is None and gid not in taken:
                result[i] = gid
                taken.add(gid)

        # 3. new IDs
        for i in range(n):
            if result[i] is None:
                result[i] = self._next_id
                taken.add(self._next_id)
                self._next_id += 1

        # bookkeeping
        for i, cluster in enumerate(clusters):
            gid = int(result[i])  # type: ignore[arg-type]
            for cam, det in cluster.items():
                if det.local_track_id >= 0:
                    self._track_map[(cam, det.local_track_id)] = gid
            if roots[i] is not None:
                self._last[gid] = (t, np.asarray(roots[i], dtype=float))
        return [int(r) for r in result]  # type: ignore[arg-type]

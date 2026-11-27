"""Multi-object tracking metrics against ground truth.

Everything here works on plain *track tables*: a sequence indexed by frame, each entry a mapping
``identity -> position`` (a metres vector for 3D tracking, or an ``x1, y1, x2, y2`` box for image
tracking).  That keeps the scoring independent of the tracker and of the file format.

Implemented (standard definitions, no external dependency):

* **CLEAR-MOT** (Bernardin & Stiefelhagen): matches, false positives, misses, *identity switches*,
  fragmentations, MOTA, MOTP;
* **IDF1 / IDP / IDR** (Ristani et al.): how long each ground-truth identity is followed by *one*
  hypothesis identity;
* **track quality**: mostly tracked / partially tracked / mostly lost;
* a **per-identity table** (coverage, switches, fragments, longest miss, error, purity) so that "every
  single tagged player" can be checked one by one rather than hidden inside an average;
* **collision analysis**: how many identity switches happen while the target is in contact with
  another target (the case a tracker is most likely to confuse).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

TrackTable = Sequence[Mapping[int, np.ndarray]]
DistanceFn = Callable[[np.ndarray, np.ndarray], np.ndarray]

_BIG = 1e6


# ----------------------------------------------------------------------------- distances


def euclid_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances between (N, D) and (M, D) positions."""
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)


def iou_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``1 - IoU`` between (N, 4) and (M, 4) ``x1, y1, x2, y2`` boxes."""
    ax1, ay1, ax2, ay2 = (a[:, i][:, None] for i in range(4))
    bx1, by1, bx2, by2 = (b[:, i][None, :] for i in range(4))
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return 1.0 - inter / np.maximum(union, 1e-12)


# ----------------------------------------------------------------------------- results


@dataclass
class SwitchEvent:
    """One identity switch: ground-truth target ``gt_id`` changed from ``old_hyp`` to ``new_hyp``."""

    frame: int
    gt_id: int
    old_hyp: int
    new_hyp: int
    nearest_gt_id: int | None  # the closest other target at that moment
    nearest_gt_dist: float | None
    in_contact: bool  # was the target in contact with another within the contact window?

    def to_dict(self) -> dict[str, Any]:
        return {
            k: (None if isinstance(v, float) and math.isnan(v) else v)
            for k, v in self.__dict__.items()
        }


@dataclass
class IdentityStats:
    gt_id: int
    frames: int = 0  # frames the target exists
    tracked: int = 0  # ... of which a hypothesis was matched
    id_switches: int = 0
    fragments: int = 0
    longest_miss: int = 0  # longest run of unmatched frames while the target exists
    errors: list[float] = field(default_factory=list)  # distance to the matched hypothesis
    hyp_ids: dict[int, int] = field(default_factory=dict)  # hypothesis id -> frames matched

    @property
    def coverage(self) -> float:
        return self.tracked / self.frames if self.frames else 1.0

    @property
    def purity(self) -> float:
        """Share of the tracked frames that carry the single most-used hypothesis identity."""
        return max(self.hyp_ids.values()) / self.tracked if self.tracked else 1.0

    @property
    def dominant_hyp(self) -> int | None:
        return max(self.hyp_ids, key=self.hyp_ids.get) if self.hyp_ids else None

    def to_dict(self, fps: float = 0.0) -> dict[str, Any]:
        err = np.asarray(self.errors, dtype=float)
        out: dict[str, Any] = {
            "gt_id": self.gt_id,
            "frames": self.frames,
            "tracked": self.tracked,
            "coverage": round(self.coverage, 4),
            "id_switches": self.id_switches,
            "fragments": self.fragments,
            "longest_miss_frames": self.longest_miss,
            "mean_error": round(float(err.mean()), 4) if len(err) else None,
            "p95_error": round(float(np.percentile(err, 95)), 4) if len(err) else None,
            "purity": round(self.purity, 4),
            "dominant_hyp": self.dominant_hyp,
            "hyp_ids": sorted(self.hyp_ids),
        }
        if fps:
            out["longest_miss_s"] = round(self.longest_miss / fps, 3)
        return out


@dataclass
class MotResult:
    frames: int
    threshold: float
    fps: float
    num_gt: int  # ground-truth detections summed over frames
    num_hyp: int
    matches: int
    fp: int
    fn: int
    idsw: int
    fm: int
    mota: float
    motp: float  # mean matched distance
    idtp: int
    idfp: int
    idfn: int
    idp: float
    idr: float
    idf1: float
    mt: int
    pt: int
    ml: int
    identities: dict[int, IdentityStats]
    switches: list[SwitchEvent]
    contact_episodes: int
    # per matched identity: frames, estimated and true positions (used by the jitter analysis)
    series: dict[int, dict[str, list]] = field(default_factory=dict, repr=False)

    @property
    def idsw_in_contact(self) -> int:
        return sum(1 for s in self.switches if s.in_contact)

    @property
    def min_coverage(self) -> float:
        return min((s.coverage for s in self.identities.values()), default=1.0)

    @property
    def identities_fully_tracked(self) -> int:
        return sum(1 for s in self.identities.values() if s.coverage >= 0.98 and s.id_switches == 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames": self.frames,
            "threshold": self.threshold,
            "gt_detections": self.num_gt,
            "hyp_detections": self.num_hyp,
            "matches": self.matches,
            "false_positives": self.fp,
            "misses": self.fn,
            "id_switches": self.idsw,
            "id_switches_in_contact": self.idsw_in_contact,
            "fragmentations": self.fm,
            "MOTA": _r(self.mota),
            "MOTP": _r(self.motp),
            "IDF1": _r(self.idf1),
            "IDP": _r(self.idp),
            "IDR": _r(self.idr),
            "mostly_tracked": self.mt,
            "partially_tracked": self.pt,
            "mostly_lost": self.ml,
            "identities": len(self.identities),
            "identities_fully_tracked": self.identities_fully_tracked,
            "min_coverage": _r(self.min_coverage),
            "contact_episodes": self.contact_episodes,
            "per_identity": [
                s.to_dict(self.fps) for s in sorted(self.identities.values(), key=lambda s: s.gt_id)
            ],
            "switch_events": [s.to_dict() for s in self.switches],
        }


def _r(v: float, nd: int = 4) -> float | None:
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), nd)


# ----------------------------------------------------------------------------- the metrics


def _stack(frame: Mapping[int, np.ndarray]) -> tuple[list[int], np.ndarray]:
    ids = list(frame)
    return ids, (
        np.stack([np.asarray(frame[i], dtype=float) for i in ids]) if ids else np.zeros((0, 0))
    )


def contact_map(gt: TrackTable, contact_dist: float) -> tuple[dict[int, set[int]], int]:
    """Frames in which each target is within ``contact_dist`` of another (metres tables only)
    and the number of distinct contact episodes (a pair staying together counts once)."""
    frames_of: dict[int, set[int]] = {}
    episodes = 0
    active: set[tuple[int, int]] = set()
    for f, frame in enumerate(gt):
        ids, pos = _stack(frame)
        now: set[tuple[int, int]] = set()
        if len(ids) > 1:
            d = euclid_distance(pos, pos)
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    if d[i, j] < contact_dist:
                        a, b = sorted((ids[i], ids[j]))
                        now.add((a, b))
                        frames_of.setdefault(a, set()).add(f)
                        frames_of.setdefault(b, set()).add(f)
        episodes += len(now - active)
        active = now
    return frames_of, episodes


def evaluate_tracks(
    gt: TrackTable,
    hyp: TrackTable,
    *,
    threshold: float,
    fps: float = 30.0,
    distance: DistanceFn = euclid_distance,
    contact_dist: float | None = 1.0,
    contact_window_s: float = 0.5,
) -> MotResult:
    """Score ``hyp`` against ``gt`` (tables of equal length, one entry per frame).

    ``threshold`` is the largest distance that still counts as "the same object" (metres for
    ``euclid_distance``; use ``0.5`` with ``iou_distance`` for IoU >= 0.5).  ``contact_dist`` (metres
    tables only; ``None`` disables) defines "in contact" for the collision analysis.
    """
    if len(gt) != len(hyp):
        raise ValueError(f"gt has {len(gt)} frames but hyp has {len(hyp)}")
    contacts, episodes = contact_map(gt, contact_dist) if contact_dist else ({}, 0)
    window = max(1, round(contact_window_s * fps))

    stats: dict[int, IdentityStats] = {}
    last_hyp: dict[int, int] = {}  # last hypothesis ever matched to a target
    prev_match: dict[int, int] = {}  # target -> hypothesis matched in the previous frame
    was_tracked: dict[int, bool] = {}
    ever_tracked: set[int] = set()
    miss_run: dict[int, int] = {}
    overlap: dict[tuple[int, int], int] = {}
    switches: list[SwitchEvent] = []
    series: dict[int, dict[str, list]] = {}
    matches = fp = fn = idsw = fm = 0
    dist_sum = 0.0
    num_gt = num_hyp = 0

    for f in range(len(gt)):
        gids, gpos = _stack(gt[f])
        hids, hpos = _stack(hyp[f])
        num_gt += len(gids)
        num_hyp += len(hids)
        D = distance(gpos, hpos) if gids and hids else np.zeros((len(gids), len(hids)))

        matched: dict[int, int] = {}  # gt id -> hyp id
        used_h: set[int] = set()
        hidx = {h: j for j, h in enumerate(hids)}
        # 1. correspondences of the previous frame survive while they stay within the threshold
        for i, g in enumerate(gids):
            h = prev_match.get(g)
            if h is not None and h in hidx and D[i, hidx[h]] < threshold:
                matched[g] = h
                used_h.add(h)
        # 2. everything else: optimal assignment under the threshold
        free_g = [i for i, g in enumerate(gids) if g not in matched]
        free_h = [j for j, h in enumerate(hids) if h not in used_h]
        if free_g and free_h:
            sub = D[np.ix_(free_g, free_h)]
            cost = np.where(sub < threshold, sub, _BIG)
            for r, c in zip(*linear_sum_assignment(cost), strict=True):
                if cost[r, c] < _BIG:
                    matched[gids[free_g[r]]] = hids[free_h[c]]
        # 3. potential identity overlaps for IDF1 (every pair close enough, not just the matched ones)
        if gids and hids:
            for i, j in zip(*np.nonzero(threshold > D), strict=True):
                key = (gids[i], hids[j])
                overlap[key] = overlap.get(key, 0) + 1

        # bookkeeping
        gindex = {g: i for i, g in enumerate(gids)}
        for g in gids:
            st = stats.setdefault(g, IdentityStats(g))
            st.frames += 1
            h = matched.get(g)
            if h is None:
                fn += 1
                miss_run[g] = miss_run.get(g, 0) + 1
                st.longest_miss = max(st.longest_miss, miss_run[g])
                was_tracked[g] = False
                continue
            matches += 1
            d = float(D[gindex[g], hidx[h]])
            dist_sum += d
            st.tracked += 1
            st.errors.append(d)
            st.hyp_ids[h] = st.hyp_ids.get(h, 0) + 1
            if g in ever_tracked and not was_tracked.get(g, False):
                st.fragments += 1
                fm += 1
            if g in last_hyp and last_hyp[g] != h:
                st.id_switches += 1
                idsw += 1
                near, near_d = None, None
                if len(gids) > 1:
                    row = (
                        euclid_distance(gpos[gindex[g] : gindex[g] + 1], gpos)[0]
                        if contact_dist
                        else np.full(len(gids), np.inf)
                    )
                    row[gindex[g]] = np.inf
                    k = int(np.argmin(row))
                    near, near_d = gids[k], float(row[k])
                in_contact = any(abs(x - f) <= window for x in contacts.get(g, ()))
                switches.append(SwitchEvent(f, g, last_hyp[g], h, near, near_d, in_contact))
            last_hyp[g] = h
            ever_tracked.add(g)
            was_tracked[g] = True
            miss_run[g] = 0
            s = series.setdefault(g, {"frame": [], "est": [], "true": [], "hyp": []})
            s["frame"].append(f)
            s["hyp"].append(h)
            s["est"].append(np.asarray(hyp[f][h], dtype=float))
            s["true"].append(np.asarray(gt[f][g], dtype=float))
        fp += len(hids) - len(set(matched.values()))
        prev_match = matched

    # IDF1: best one-to-one pairing of target and hypothesis identities over the whole sequence
    g_all = sorted({g for g, _ in overlap} | set(stats))
    h_all = sorted({h for _, h in overlap})
    idtp = 0
    if g_all and h_all:
        gi = {g: i for i, g in enumerate(g_all)}
        hi = {h: j for j, h in enumerate(h_all)}
        M = np.zeros((len(g_all), len(h_all)))
        for (g, h), n in overlap.items():
            M[gi[g], hi[h]] = n
        r, c = linear_sum_assignment(-M)
        idtp = int(M[r, c].sum())
    idfn, idfp = num_gt - idtp, num_hyp - idtp
    idp = idtp / (idtp + idfp) if idtp + idfp else 1.0
    idr = idtp / (idtp + idfn) if idtp + idfn else 1.0
    idf1 = 2 * idtp / (2 * idtp + idfp + idfn) if (2 * idtp + idfp + idfn) else 1.0
    mt = sum(1 for s in stats.values() if s.coverage >= 0.8)
    ml = sum(1 for s in stats.values() if s.coverage < 0.2)

    return MotResult(
        frames=len(gt), threshold=threshold, fps=fps, num_gt=num_gt, num_hyp=num_hyp,
        matches=matches, fp=fp, fn=fn, idsw=idsw, fm=fm,
        mota=1.0 - (fn + fp + idsw) / num_gt if num_gt else 1.0,
        motp=dist_sum / matches if matches else float("nan"),
        idtp=idtp, idfp=idfp, idfn=idfn, idp=idp, idr=idr, idf1=idf1,
        mt=mt, pt=len(stats) - mt - ml, ml=ml,
        identities=stats, switches=switches, contact_episodes=episodes, series=series,
    )  # fmt: skip

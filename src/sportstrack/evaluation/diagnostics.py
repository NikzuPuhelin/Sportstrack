"""Checks of a tracking result that need no ground truth.

Real footage rarely comes with labels.  What can still be said from the tracker's output alone is
where its identities are *suspicious*:

* **possible ID swaps** - two tracks came into contact and, afterwards, each continues from where
  the *other* was heading;
* **possible fragmentation** - a track ended and, a moment later and close by, another began (one
  person, two IDs);
* **short-lived tracks** - flicker, ghosts and one-off detections;
* **gaps, jumps and jitter** - holes in a track, steps no human could make, shake.

None of these is proof - a swap candidate is a place to look at the video - but a result with no
suspects, on a clip with players in contact, is a result worth believing, and one with dozens is not.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations, pairwise
from typing import Any

import numpy as np

Table = Sequence[Mapping[int, np.ndarray]]


@dataclass
class Suspect:
    kind: str  # "swap" | "fragmentation"
    frame: int
    time_s: float
    ids: tuple[int, int]
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "frame": self.frame,
            "time_s": round(self.time_s, 2),
            "ids": list(self.ids),
            "detail": self.detail,
        }


@dataclass
class Diagnosis:
    unit: str
    frames: int
    fps: float
    tracks: dict[int, dict[str, Any]] = field(default_factory=dict)
    suspects: list[Suspect] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit": self.unit,
            "frames": self.frames,
            "fps": self.fps,
            "summary": self.summary,
            "suspects": [s.to_dict() for s in self.suspects],
            "tracks": {str(k): v for k, v in sorted(self.tracks.items())},
        }


def _series(table: Table, ndim: int) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    frames: dict[int, list[int]] = {}
    pos: dict[int, list[np.ndarray]] = {}
    for f, row in enumerate(table):
        for tid, p in row.items():
            frames.setdefault(tid, []).append(f)
            pos.setdefault(tid, []).append(np.asarray(p, float)[:ndim])
    return {t: (np.array(frames[t]), np.stack(pos[t])) for t in frames}


def _segments(fr: np.ndarray, max_gap: int = 1) -> list[slice]:
    """Runs of (almost) consecutive frames."""
    cuts = np.flatnonzero(np.diff(fr) > max_gap) + 1
    edges = [0, *cuts.tolist(), len(fr)]
    return [slice(a, b) for a, b in pairwise(edges)]


def _jitter(fr: np.ndarray, pos: np.ndarray, fps: float, window_s: float) -> float:
    """RMS distance of the track from its own moving average (what is left after the motion)."""
    w = max(3, round(window_s * fps) | 1)
    acc, n = 0.0, 0
    for seg in _segments(fr):
        p = pos[seg]
        if len(p) < w:
            continue
        kernel = np.ones(w) / w
        mean = np.stack([np.convolve(p[:, d], kernel, mode="valid") for d in range(p.shape[1])], 1)
        mid = p[w // 2 : w // 2 + len(mean)]
        acc += float(((mid - mean) ** 2).sum())
        n += len(mean)
    return float(np.sqrt(acc / n)) if n else float("nan")


def _velocity(fr: np.ndarray, pos: np.ndarray, i_end: int, fps: float, n: int = 6) -> np.ndarray:
    """Velocity (units/s) over the last ``n`` observations up to index ``i_end`` (inclusive)."""
    i0 = max(0, i_end - n + 1)
    if i_end <= i0 or fr[i_end] == fr[i0]:
        return np.zeros(pos.shape[1])
    return (pos[i_end] - pos[i0]) / ((fr[i_end] - fr[i0]) / fps)


def diagnose(
    table: Table,
    *,
    fps: float,
    ndim: int = 2,
    unit: str = "m",
    max_speed: float | None = 12.0,
    contact_dist: float = 1.0,
    link_dist: float = 2.0,
    link_window_s: float = 1.5,
    short_frames: int = 10,
    jitter_window_s: float = 0.5,
    predicted: Table | None = None,
) -> Diagnosis:
    """Diagnose a track table (``table[frame][track_id] -> position``).

    ``ndim`` leading coordinates form the position (2 = the ground plane, 3 = full 3D).  Pass
    ``max_speed=None`` where speeds mean nothing (image coordinates of a moving camera).
    ``predicted[frame][id]`` (optional) marks frames a tracker merely extrapolated.
    """
    series = _series(table, ndim)
    n_frames = len(table)
    out = Diagnosis(unit=unit, frames=n_frames, fps=fps)
    link_frames = round(link_window_s * fps)

    for tid, (fr, pos) in sorted(series.items()):
        gaps = [int(b - a - 1) for a, b in pairwise(fr) if b - a > 1]
        info: dict[str, Any] = {
            "first": int(fr[0]),
            "last": int(fr[-1]),
            "frames": len(fr),
            "gaps": len(gaps),
            "longest_gap_s": round(max(gaps, default=0) / fps, 2),
            "jitter": _round(_jitter(fr, pos, fps, jitter_window_s)),
        }
        if max_speed is not None and len(fr) > 1:
            step = np.linalg.norm(np.diff(pos, axis=0), axis=1) / (np.diff(fr) / fps)
            near = np.diff(fr) <= 2
            info["max_speed"] = _round(float(step[near].max())) if near.any() else None
            info["jump_frames"] = int((step[near] > max_speed).sum())
        if predicted is not None:
            flags = [bool(predicted[int(f)].get(tid, False)) for f in fr]
            info["predicted_share"] = round(float(np.mean(flags)), 3)
        out.tracks[tid] = info

    # ---- possible ID swaps: contact, then each track continues from the *other's* heading
    runs: dict[tuple[int, int], list[list[int]]] = {}
    for f, row in enumerate(table):
        ids = [i for i in row if i in series]
        for a, b in combinations(sorted(ids), 2):
            if (
                np.linalg.norm(np.asarray(row[a], float)[:ndim] - np.asarray(row[b], float)[:ndim])
                < contact_dist
            ):
                r = runs.setdefault((a, b), [])
                if r and f - r[-1][1] <= 2:
                    r[-1][1] = f
                else:
                    r.append([f, f])
    horizon = max(2, round(0.5 * fps))
    for (a, b), episodes in runs.items():
        for s, e in episodes:
            states = {}
            for tid in (a, b):
                fr, pos = series[tid]
                before = np.flatnonzero(fr < s)
                after = np.flatnonzero((fr > e) & (fr <= e + horizon))
                if not len(before) or not len(after) or s - fr[before[-1]] > horizon:
                    break
                i0, i1 = before[-1], after[0]
                states[tid] = (fr[i0], pos[i0], _velocity(fr, pos, i0, fps), fr[i1], pos[i1])
            else:
                predicted_to = {
                    t: st[1] + st[2] * ((st[3] - st[0]) / fps) for t, st in states.items()
                }
                observed = {t: st[4] for t, st in states.items()}
                straight = sum(float(np.linalg.norm(observed[t] - predicted_to[t])) for t in (a, b))
                swapped = float(np.linalg.norm(observed[a] - predicted_to[b])) + float(
                    np.linalg.norm(observed[b] - predicted_to[a])
                )
                if swapped < 0.6 * straight and straight > 0.5 * contact_dist:
                    out.suspects.append(
                        Suspect(
                            "swap",
                            e,
                            e / fps,
                            (a, b),
                            f"in contact for {(e - s + 1) / fps:.1f} s; afterwards each continues "
                            f"as the other was heading (misfit {straight:.1f} vs {swapped:.1f} {unit})",
                        )
                    )

    # ---- possible fragmentation: one track ends, another begins close by, soon after
    ends = [
        (t, int(fr[-1]), pos[-1], _velocity(fr, pos, len(fr) - 1, fps))
        for t, (fr, pos) in series.items()
        if fr[-1] < n_frames - 1 - link_frames // 3
    ]
    starts = [
        (t, int(fr[0]), pos[0]) for t, (fr, pos) in series.items() if fr[0] > link_frames // 3
    ]
    best: dict[int, tuple[float, int]] = {}
    for tx, e, pe, ve in ends:
        for ty, s, ps in starts:
            if tx == ty or not 0 < s - e <= link_frames:
                continue
            dt = (s - e) / fps
            guess = pe + 0.5 * ve * dt
            d = float(np.linalg.norm(ps - guess))
            if d <= link_dist + 1.0 * dt and (tx not in best or d < best[tx][0]):
                best[tx] = (d, ty)
    claimed: dict[int, tuple[float, int]] = {}
    for tx, (d, ty) in best.items():
        if ty not in claimed or d < claimed[ty][0]:
            claimed[ty] = (d, tx)
    for ty, (d, tx) in sorted(claimed.items()):
        out.suspects.append(
            Suspect(
                "fragmentation",
                out.tracks[ty]["first"],
                out.tracks[ty]["first"] / fps,
                (tx, ty),
                f"track {tx} ended at {out.tracks[tx]['last'] / fps:.1f} s and track {ty} began "
                f"{d:.1f} {unit} from where it was heading {(out.tracks[ty]['first'] - out.tracks[tx]['last']) / fps:.1f} s later",
            )
        )

    short = [t for t, i in out.tracks.items() if i["frames"] <= short_frames]
    jit = [i["jitter"] for i in out.tracks.values() if i["jitter"] is not None]
    peak = max((len(row) for row in table), default=0)
    out.summary = {
        "tracks": len(out.tracks),
        "peak_simultaneous_tracks": peak,
        # in a scene where everybody stays in view, every ID beyond the number present at once
        # is one the tracker handed out a second time to somebody it had already named
        "identity_churn": max(0, len(out.tracks) - peak),
        "possible_id_swaps": sum(s.kind == "swap" for s in out.suspects),
        "possible_fragmentations": sum(s.kind == "fragmentation" for s in out.suspects),
        "short_lived_tracks": len(short),
        "short_lived_ids": short[:20],
        "tracks_with_gaps": sum(i["gaps"] > 0 for i in out.tracks.values()),
        "jump_frames": sum(i.get("jump_frames", 0) for i in out.tracks.values()),
        "jitter_median": _round(float(np.median(jit))) if jit else None,
        "jitter_worst": _round(float(max(jit))) if jit else None,
    }
    if predicted is not None:
        shares = [i["predicted_share"] for i in out.tracks.values()]
        out.summary["predicted_share_mean"] = round(float(np.mean(shares)), 3) if shares else None
    return out


def _round(v: float | None, nd: int = 4) -> float | None:
    return None if v is None or math.isnan(v) else round(v, nd)


def format_diagnosis(d: Diagnosis, *, title: str = "tracks", limit: int = 12) -> str:
    s = d.summary
    lines = [
        f"== {title} (no ground truth) ==  {s['tracks']} tracks, {d.frames} frames at {d.fps:g} fps",
        f"  identity churn {s['identity_churn']} ({s['tracks']} IDs handed out, at most "
        f"{s['peak_simultaneous_tracks']} present at once)",
        f"  possible ID swaps {s['possible_id_swaps']}   possible fragmentations "
        f"{s['possible_fragmentations']}   short-lived tracks {s['short_lived_tracks']}   "
        f"tracks with gaps {s['tracks_with_gaps']}",
        f"  jitter {s['jitter_median']} typical / {s['jitter_worst']} worst {d.unit}   "
        f"impossible jumps {s['jump_frames']}",
    ]
    if "predicted_share_mean" in s:
        lines.append(
            f"  extrapolated (nobody saw them): {s['predicted_share_mean']:.1%} of track-frames"
        )
    for sus in sorted(d.suspects, key=lambda x: x.time_s)[:limit]:
        lines.append(
            f"  {sus.kind:13s} @ {sus.time_s:6.2f} s  ids {sus.ids[0]} / {sus.ids[1]}: {sus.detail}"
        )
    if len(d.suspects) > limit:
        lines.append(f"  ... and {len(d.suspects) - limit} more (see the JSON report)")
    return "\n".join(lines)

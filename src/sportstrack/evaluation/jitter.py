"""Smoothness of tracks: jitter, speed error and physically impossible jumps.

Identity metrics say *who* is who; these say whether the position and speed of each target are
*steady enough to use*.  A tracker can score perfectly on identity and still hand a coach a speed
trace that spikes every other frame.

All numbers are computed per matched ground-truth identity (see :class:`MotResult.series`) and then
summarised over identities.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .mot import MotResult


@dataclass
class IdentityJitter:
    gt_id: int
    rmse: float  # position error against the truth (same units as the tables)
    jitter: float  # RMS of the high-frequency part of that error: pure frame-to-frame noise
    max_step_speed: float  # fastest frame-to-frame movement of the estimate (units / s)
    jump_frames: int  # frames whose implied speed exceeds ``max_speed``
    speed_rmse: float | None = None  # reported speed vs the true speed (needs a speed table)
    speed_spikes: int = 0  # frames where the reported speed is off by more than ``spike``
    speed_frames: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            k: (None if v is None else (round(v, 4) if isinstance(v, float) else v))
            for k, v in self.__dict__.items()
        }


def _runs(frames: Sequence[int]) -> list[tuple[int, int]]:
    """Index ranges [a, b) of consecutive frame numbers."""
    out, start = [], 0
    for i in range(1, len(frames) + 1):
        if i == len(frames) or frames[i] != frames[i - 1] + 1:
            out.append((start, i))
            start = i
    return out


def _highpass(e: np.ndarray, window: int) -> np.ndarray:
    """``e`` minus its centred moving average (edge-corrected)."""
    k = max(3, window | 1)
    pad = k // 2
    padded = np.pad(e, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(k) / k
    smooth = np.stack(
        [np.convolve(padded[:, d], kernel, mode="valid") for d in range(e.shape[1])], axis=1
    )
    return e - smooth


def jitter_stats(
    result: MotResult,
    *,
    fps: float,
    max_speed: float,
    window_s: float = 0.5,
    speed_hyp: Sequence[Mapping[int, float]] | None = None,
    speed_true: Sequence[Mapping[int, float]] | None = None,
    speed_spike: float = 3.0,
) -> dict[int, IdentityJitter]:
    """Per-identity smoothness.  ``max_speed`` is the physical limit (m/s) used to count jumps.

    When ``speed_hyp`` (tracker-reported speed per frame / identity) and ``speed_true`` are given the
    reported speed is compared with the truth as well.
    """
    out: dict[int, IdentityJitter] = {}
    window = max(3, round(window_s * fps))
    for g, s in result.series.items():
        frames = s["frame"]
        est = np.stack(s["est"])[:, :2] if len(frames) else np.zeros((0, 2))
        true = np.stack(s["true"])[:, :2] if len(frames) else np.zeros((0, 2))
        err = est - true
        rmse = float(np.sqrt((err**2).sum(axis=1).mean())) if len(err) else float("nan")
        hp_sq, n_hp, jumps, max_v = 0.0, 0, 0, 0.0
        for a, b in _runs(frames):
            if b - a >= 3:
                hp = _highpass(err[a:b], window)
                hp_sq += float((hp**2).sum())
                n_hp += b - a
            if b - a >= 2:
                v = np.linalg.norm(np.diff(est[a:b], axis=0), axis=1) * fps
                max_v = max(max_v, float(v.max()))
                jumps += int((v > max_speed).sum())
        ij = IdentityJitter(
            g, rmse, float(np.sqrt(hp_sq / n_hp)) if n_hp else float("nan"), max_v, jumps
        )
        if speed_hyp is not None and speed_true is not None:
            diffs = []
            for f, hid in zip(frames, s["hyp"], strict=True):
                sh = speed_hyp[f].get(hid)
                st = speed_true[f].get(g)
                if sh is not None and st is not None and np.isfinite(sh) and np.isfinite(st):
                    diffs.append(sh - st)
            if diffs:
                d = np.asarray(diffs)
                ij.speed_rmse = float(np.sqrt((d**2).mean()))
                ij.speed_spikes = int((np.abs(d) > speed_spike).sum())
                ij.speed_frames = len(d)
        out[g] = ij
    return out


def summarise(per_identity: Mapping[int, IdentityJitter]) -> dict[str, Any]:
    """Worst-case and typical values over identities."""
    vals = list(per_identity.values())
    if not vals:
        return {}

    def col(name):
        a = np.asarray(
            [getattr(v, name) for v in vals if getattr(v, name) is not None], dtype=float
        )
        return a[np.isfinite(a)]

    out: dict[str, Any] = {}
    for name in ("rmse", "jitter", "speed_rmse"):
        a = col(name)
        if len(a):
            out[f"{name}_median"] = round(float(np.median(a)), 4)
            out[f"{name}_worst"] = round(float(a.max()), 4)
    out["jump_frames"] = int(sum(v.jump_frames for v in vals))
    out["speed_spikes"] = int(sum(v.speed_spikes for v in vals))
    out["max_step_speed"] = round(float(max(v.max_step_speed for v in vals)), 3)
    return out

"""Accuracy metrics for ground-truth comparisons (synthetic scenes now, mocap / surveyed targets later)."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from itertools import pairwise

import numpy as np


def mpjpe(estimated: np.ndarray, truth: np.ndarray) -> float:
    """Mean per-joint position error (same units as the inputs), ignoring NaN joints."""
    err = np.linalg.norm(np.asarray(estimated, float) - np.asarray(truth, float), axis=-1)
    return float(np.nanmean(err)) if np.isfinite(err).any() else float("nan")


def count_id_switches(sequences: Mapping[Hashable, Sequence[int | None]]) -> int:
    """Identity switches: for each ground-truth subject, how often its predicted ID changes.

    ``None`` entries (subject not tracked in that frame) are skipped, so a gap followed by the
    *same* ID is not a switch while a gap followed by a *different* ID is.
    """
    switches = 0
    for seq in sequences.values():
        seen = [s for s in seq if s is not None]
        switches += sum(1 for a, b in pairwise(seen) if a != b)
    return switches

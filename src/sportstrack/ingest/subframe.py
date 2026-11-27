"""Sub-frame temporal correction of 2D detections.

Cameras are sampled onto the reference timeline by picking the *nearest* source frame, which
leaves each camera up to half a source frame away from the ideal instant
(:attr:`CameraFrame.sub_frame_residual`, in source frames, ``ideal - actual``).  A player moving
at 8 m/s with a 30 fps camera is displaced ~13 cm by a half-frame error - more than enough to
break the < 0.5 m epipolar gate's margin and to smear triangulated keypoints.

:class:`SubFrameCorrector` moves each camera's detections to the ideal instant using the same
object's detection in the previous distinct source frame (linear interpolation when the ideal
instant lies before the sampled frame, one-step linear extrapolation when it lies after - the
pipeline is causal and never looks ahead).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..types import CameraFrame, EquipmentDetection2D, PersonDetection2D
from .sync import interpolate_pose2d

_EPS = 1e-3  # residuals below this (in source frames) are not worth correcting


@dataclass
class _Sample:
    source_index: int
    value: np.ndarray


class _History:
    """Last two *distinct* source-frame samples per key."""

    def __init__(self) -> None:
        self.prev: dict = {}
        self.cur: dict = {}

    def push(self, key, source_index: int, value: np.ndarray) -> _Sample | None:
        """Record ``value`` and return the previous distinct sample for ``key`` (if any)."""
        cur = self.cur.get(key)
        if cur is not None and cur.source_index == source_index:
            return self.prev.get(key)  # the same source frame seen again (fps up-sampling)
        if cur is not None:
            self.prev[key] = cur
        self.cur[key] = _Sample(source_index, value)
        return self.prev.get(key)

    def retain(self, keys: set) -> None:
        self.prev = {k: v for k, v in self.prev.items() if k in keys}
        self.cur = {k: v for k, v in self.cur.items() if k in keys}


class SubFrameCorrector:
    """Per-pipeline state; one instance serves all cameras."""

    def __init__(self, max_alpha: float = 1.5):
        if max_alpha < 1.0:
            raise ValueError("max_alpha must be >= 1")
        self.max_alpha = max_alpha
        self._people: dict[str, _History] = {}
        self._equipment: dict[str, _History] = {}

    # ------------------------------------------------------------------ helpers
    def _alpha(self, frame: CameraFrame, prev: _Sample | None, cur_index: int) -> float | None:
        r = frame.sub_frame_residual
        if prev is None or abs(r) < _EPS or prev.source_index >= cur_index:
            return None
        gap = cur_index - prev.source_index
        return float(np.clip(1.0 + r / gap, 0.0, self.max_alpha))

    # ------------------------------------------------------------------ people
    def correct_people(
        self, frame: CameraFrame, people: Sequence[PersonDetection2D]
    ) -> list[PersonDetection2D]:
        """Return detections moved to the ideal instant; inputs are never modified."""
        hist = self._people.setdefault(frame.camera_id, _History())
        out: list[PersonDetection2D] = []
        seen: set[int] = set()
        for det in people:
            tid = det.local_track_id
            if tid < 0:  # untracked: no identity to interpolate along
                out.append(det)
                continue
            seen.add(tid)
            prev = hist.push(tid, frame.source_index, det.keypoints)
            alpha = self._alpha(frame, prev, frame.source_index)
            if alpha is None or prev is None:
                out.append(det)
                continue
            both = (prev.value[:, 2] > 0) & (det.keypoints[:, 2] > 0)
            interp = interpolate_pose2d(prev.value, det.keypoints, alpha)
            kp = det.keypoints.copy()
            kp[both, :2] = interp[both, :2]  # confidence stays that of the sampled frame
            shift = (
                (kp[both, :2] - det.keypoints[both, :2]).mean(axis=0) if both.any() else np.zeros(2)
            )
            out.append(
                dataclasses.replace(det, keypoints=kp, bbox_xyxy=det.bbox_xyxy + np.tile(shift, 2))
            )
        hist.retain(seen)
        return out

    # ------------------------------------------------------------------ equipment
    def correct_equipment(
        self, frame: CameraFrame, detections: Sequence[EquipmentDetection2D]
    ) -> list[EquipmentDetection2D]:
        """Interpolate box centres of labels that occur exactly once per frame (e.g. one ball).

        Equipment has no per-camera track IDs, so identity is only certain when a label is
        unambiguous; labels with several instances are passed through uncorrected.
        """
        hist = self._equipment.setdefault(frame.camera_id, _History())
        by_label: dict[str, list[EquipmentDetection2D]] = {}
        for d in detections:
            by_label.setdefault(d.label, []).append(d)
        out: list[EquipmentDetection2D] = []
        seen: set[str] = set()
        for label, group in by_label.items():
            if len(group) != 1:
                out.extend(group)
                continue
            det = group[0]
            seen.add(label)
            prev = hist.push(label, frame.source_index, det.bbox_xyxy)
            alpha = self._alpha(frame, prev, frame.source_index)
            if alpha is None or prev is None:
                out.append(det)
            else:
                box = (1.0 - alpha) * prev.value + alpha * det.bbox_xyxy
                out.append(dataclasses.replace(det, bbox_xyxy=box))
        hist.retain(seen)
        return out

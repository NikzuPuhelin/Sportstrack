"""Detector interfaces.

Anything satisfying these Protocols can be dropped into the pipeline: a real YOLO wrapper, a
TensorRT engine, a different pose model, or the synthetic detectors used in tests.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from ..types import CameraFrame, EquipmentDetection2D, PersonDetection2D


class PoseTracker(Protocol):
    """Stream A. Stateful: owns one per-camera tracker so local track IDs persist across frames."""

    def track(self, frame: CameraFrame) -> list[PersonDetection2D]: ...


class EquipmentDetector(Protocol):
    """Stream B. Stateless per frame; temporal smoothing happens later in 3D."""

    def detect(self, frame: CameraFrame) -> list[EquipmentDetection2D]: ...


class AppearanceEncoder(Protocol):
    """Appearance feature for cross-camera Re-ID. Return ``None`` if the crop is unusable."""

    def embed(self, image: np.ndarray, bbox_xyxy: np.ndarray) -> np.ndarray | None: ...


class NullEquipmentDetector:
    """Detects nothing.  Use it to run pose-only tracking (e.g. for speed on weak hardware)."""

    def detect(self, frame: CameraFrame) -> list[EquipmentDetection2D]:
        return []

"""Core data containers passed between pipeline stages.

Conventions
-----------
* Image coordinates are pixels, origin top-left, x right / y down.
* World coordinates are metres in the single metric frame defined by the extrinsic
  calibration (typically Z up, origin at a field landmark).
* Missing / unreconstructed values are ``NaN`` (serialised as JSON ``null`` / empty CSV cell).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol

import numpy as np

from .skeleton import NUM_KEYPOINTS, root_position

# --------------------------------------------------------------------------- Stage 1 types


@dataclass
class CameraFrame:
    """One image from one camera, already placed on the shared reference timeline."""

    camera_id: str
    index: int  # frame index on the reference timeline
    timestamp: float  # seconds on the reference timeline
    image: np.ndarray  # BGR, HxWx3 (treat as read-only)
    source_index: int = 0  # index of the frame actually read from this camera's file
    sub_frame_residual: float = 0.0  # (ideal - actual) sample time, in source frames


@dataclass
class SyncedFrameSet:
    """All cameras' frames for one instant of the reference timeline."""

    index: int
    timestamp: float
    frames: dict[str, CameraFrame]


class FrameSource(Protocol):
    fps: float

    def __iter__(self) -> Iterator[SyncedFrameSet]: ...

    def close(self) -> None: ...


# --------------------------------------------------------------------------- Stage 3 types


@dataclass
class PersonDetection2D:
    """Stream A output for one person in one camera view."""

    camera_id: str
    local_track_id: int  # per-camera tracker ID (BoT-SORT / ByteTrack); -1 if unassigned
    bbox_xyxy: np.ndarray  # (4,)
    score: float
    keypoints: np.ndarray  # (17, 3): x, y, confidence (confidence 0 = filtered out)
    embedding: np.ndarray | None = None  # appearance Re-ID feature


@dataclass
class EquipmentDetection2D:
    """Stream B output: one piece of equipment in one camera view."""

    camera_id: str
    label: str
    bbox_xyxy: np.ndarray  # (4,)
    score: float

    @property
    def center(self) -> np.ndarray:
        x1, y1, x2, y2 = self.bbox_xyxy
        return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])


# --------------------------------------------------------------------------- Stage 4/5 types


class EventType(str, Enum):
    POSSESSION_START = "possession_start"
    POSSESSION_END = "possession_end"
    STRIKE = "strike"
    RELEASE = "release"  # pass / throw / kick: equipment leaves a holder at speed


@dataclass
class Player3D:
    """A globally-identified player reconstructed in the world frame."""

    global_id: int
    keypoints: np.ndarray  # (17, 3) metres, NaN where not reconstructed
    confidence: np.ndarray  # (17,) mean 2D confidence of contributing views
    n_views: np.ndarray  # (17,) int, number of views used per keypoint
    reproj_error_px: np.ndarray  # (17,) mean reprojection error of the DLT solution
    source_tracks: dict[str, int] = field(default_factory=dict)  # camera_id -> local track id
    raw_keypoints: np.ndarray | None = None  # pre-filter copy, for debugging
    # Filled in by the kinematics stage:
    joint_angles_deg: dict[str, float] = field(default_factory=dict)
    joint_angular_velocity_dps: dict[str, float] = field(default_factory=dict)
    keypoint_velocity_mps: np.ndarray | None = None  # (17, 3)
    # Filled in by the track-first fusion (see fusion/track_fusion.py):
    predicted: bool = False  # no camera saw this player this frame: position is the motion model's
    team: int | None = None  # 0 / 1 / ... from the appearance clusters, None if unknown
    root_filtered: np.ndarray | None = None  # (3,) Kalman-filtered hip-midpoint position
    root_velocity_mps: np.ndarray | None = None  # (3,) Kalman velocity estimate

    @property
    def root(self) -> np.ndarray | None:
        if self.root_filtered is not None:
            return self.root_filtered
        return root_position(self.keypoints)

    @property
    def root_speed_mps(self) -> float:
        """Speed of the hip midpoint, NaN if velocities are not available yet."""
        if self.root_velocity_mps is not None:
            return float(np.linalg.norm(self.root_velocity_mps))
        if self.keypoint_velocity_mps is None:
            return float("nan")
        from .skeleton import KP

        v = self.keypoint_velocity_mps[[KP["left_hip"], KP["right_hip"]]]
        v = v[np.isfinite(v).all(axis=1)]
        return float(np.linalg.norm(v.mean(axis=0))) if len(v) else float("nan")

    def keypoint_speed_mps(self) -> np.ndarray:
        if self.keypoint_velocity_mps is None:
            return np.full(NUM_KEYPOINTS, np.nan)
        return np.linalg.norm(self.keypoint_velocity_mps, axis=1)


@dataclass
class EquipmentObservation3D:
    """One triangulated (unfiltered) equipment measurement for a single frame."""

    label: str
    position: np.ndarray  # (3,) metres
    n_views: int
    score: float
    reproj_error_px: float
    cov: np.ndarray | None = None  # (3, 3) m^2 position covariance from the camera geometry


@dataclass
class Equipment3D:
    """A Kalman-filtered 3D equipment track."""

    track_id: int
    label: str
    position: np.ndarray  # (3,) metres
    velocity: np.ndarray  # (3,) m/s
    observed: bool  # False when the position is a Kalman prediction bridging a detection gap
    score: float = 0.0
    held_by: int | None = None  # player it is assumed to be hidden with while ``observed`` is False

    @property
    def speed_mps(self) -> float:
        return float(np.linalg.norm(self.velocity))


@dataclass
class InteractionEvent:
    type: EventType
    frame_index: int
    timestamp: float
    player_id: int
    equipment_id: int
    keypoint: str  # contact keypoint closest to the equipment
    distance_m: float
    equipment_speed_mps: float


@dataclass
class FrameResult:
    """Everything the pipeline knows about one synchronised instant."""

    frame_index: int
    timestamp: float
    players: list[Player3D] = field(default_factory=list)
    equipment: list[Equipment3D] = field(default_factory=list)
    events: list[InteractionEvent] = field(default_factory=list)


@dataclass
class Ball2D:
    """One tracked ball in one camera frame (image space; see ``BallTracker2D``)."""

    track_id: int
    center: np.ndarray  # (2,) px
    bbox_xyxy: np.ndarray  # (4,) px
    score: float  # detector confidence of this sighting; 0 when the position is only predicted
    observed: bool  # False = the motion model bridging a gap
    velocity: np.ndarray  # (2,) px/s
    hits: int = 0  # sightings the track is built from
    primary: bool = False  # the most convincing ball of this frame


@dataclass
class CameraObservations2D:
    """One camera's detections for one frame (uncalibrated / single-camera tracking)."""

    people: list[PersonDetection2D] = field(default_factory=list)
    equipment: list[EquipmentDetection2D] = field(default_factory=list)
    ball_tracks: list[Ball2D] = field(default_factory=list)  # filled by the clip tracker
    # False: the object detector was not run on this picture (``equipment.every_n_frames``), so an empty
    # ``equipment`` means "not looked at", not "nothing there".
    equipment_checked: bool = True


@dataclass
class FrameResult2D:
    """2D-mode counterpart of :class:`FrameResult`: per-camera detections, no 3D fusion."""

    frame_index: int
    timestamp: float
    cameras: dict[str, CameraObservations2D] = field(default_factory=dict)
    # In a per-source tracking file: the frame set of the session's ``tracking.jsonl`` this belongs to.
    set_index: int | None = None
    # When each camera's own picture of this set was taken (the set's ``timestamp`` is one time for all); the
    # per-source tracking files use it.  Not part of tracking.jsonl.
    camera_timestamps: dict[str, float] | None = None

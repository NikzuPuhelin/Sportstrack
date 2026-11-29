"""Stage 3 detectors. Heavy imports (ultralytics, sahi) happen lazily inside the wrappers."""

from .base import AppearanceEncoder, EquipmentDetector, NullEquipmentDetector, PoseTracker
from .equipment import YoloEquipmentDetector, parse_detect_results
from .pose import YoloPoseTracker, parse_pose_results
from .reid import ColorHistogramEncoder, reid_distance
from .shared import (
    EquipmentGroup,
    EquipmentView,
    GroupUnsupportedError,
    PoseGroup,
    PoseView,
    assemble_people,
)

__all__ = [
    "AppearanceEncoder",
    "ColorHistogramEncoder",
    "EquipmentDetector",
    "EquipmentGroup",
    "EquipmentView",
    "GroupUnsupportedError",
    "NullEquipmentDetector",
    "PoseGroup",
    "PoseTracker",
    "PoseView",
    "YoloEquipmentDetector",
    "YoloPoseTracker",
    "assemble_people",
    "parse_detect_results",
    "parse_pose_results",
    "reid_distance",
]

"""Stage 3 detectors. Heavy imports (ultralytics, sahi) happen lazily inside the wrappers."""

from .base import AppearanceEncoder, EquipmentDetector, NullEquipmentDetector, PoseTracker
from .equipment import YoloEquipmentDetector, parse_detect_results
from .pose import YoloPoseTracker, parse_pose_results
from .reid import ColorHistogramEncoder, reid_distance

__all__ = [
    "AppearanceEncoder",
    "ColorHistogramEncoder",
    "EquipmentDetector",
    "NullEquipmentDetector",
    "PoseTracker",
    "YoloEquipmentDetector",
    "YoloPoseTracker",
    "parse_detect_results",
    "parse_pose_results",
    "reid_distance",
]

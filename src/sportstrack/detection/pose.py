"""Stage 3, Stream A: multi-person pose + persistent per-camera IDs (YOLOv8-Pose + BoT-SORT/ByteTrack)."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..backend.weights import resolve_weights
from ..config import PoseConfig
from ..skeleton import NUM_KEYPOINTS
from ..types import CameraFrame, PersonDetection2D
from .device import resolve_device


def _to_numpy(x: Any) -> np.ndarray:
    """Torch tensors (possibly on GPU) and plain arrays both become float64 numpy."""
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    return np.asarray(x, dtype=float)


def keypoints_with_conf(kps: Any, keypoint_conf_min: float) -> np.ndarray:
    """``(people, 17, 3)`` x, y, confidence from Ultralytics ``Keypoints``; a confidence below
    ``keypoint_conf_min`` becomes 0 (the coordinates are kept, for debugging)."""
    xy = _to_numpy(kps.xy).reshape(-1, NUM_KEYPOINTS, 2)
    conf = (
        np.ones(xy.shape[:2])
        if getattr(kps, "conf", None) is None
        else _to_numpy(kps.conf).reshape(-1, NUM_KEYPOINTS)
    )
    conf = np.where(conf >= keypoint_conf_min, conf, 0.0)
    return np.concatenate([xy, conf[..., None]], axis=2)


def parse_pose_results(
    result: Any, camera_id: str, keypoint_conf_min: float = 0.5
) -> list[PersonDetection2D]:
    """Convert one Ultralytics ``Results`` object into :class:`PersonDetection2D` records.

    Keypoints below ``keypoint_conf_min`` get confidence 0 (spec: >= 0.5 purges low-confidence
    keypoint hallucinations during full-body occlusion); their coordinates are kept for debugging.
    Detections the tracker has not yet assigned an ID to receive ``local_track_id = -1``.
    """
    boxes, kps = getattr(result, "boxes", None), getattr(result, "keypoints", None)
    if boxes is None or kps is None:
        return []
    xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
    if len(xyxy) == 0:
        return []
    score = _to_numpy(boxes.conf).reshape(-1)
    ids = None if getattr(boxes, "id", None) is None else _to_numpy(boxes.id).reshape(-1)
    keypoints = keypoints_with_conf(kps, keypoint_conf_min)

    out = []
    for i in range(len(xyxy)):
        out.append(
            PersonDetection2D(
                camera_id=camera_id,
                local_track_id=int(ids[i]) if ids is not None else -1,
                bbox_xyxy=xyxy[i],
                score=float(score[i]),
                keypoints=keypoints[i].copy(),
            )
        )
    return out


class YoloPoseTracker:
    """Wraps ``ultralytics.YOLO(...).track``.

    One instance per camera: Ultralytics keeps the BoT-SORT/ByteTrack state inside the model's
    predictor, so sharing a model across cameras would mix their tracks.
    """

    def __init__(self, cfg: PoseConfig, camera_id: str):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "ultralytics is required for real pose inference: pip install 'sportstrack[models]'"
            ) from e
        self.cfg = cfg
        self.camera_id = camera_id
        self.model = YOLO(resolve_weights(cfg.weights))
        self._device = resolve_device(cfg.device)

    def reset(self) -> None:
        """Forget every track (call at a cut in the broadcast: nobody carries over)."""
        for tracker in getattr(getattr(self.model, "predictor", None), "trackers", None) or []:
            tracker.reset()

    def track(
        self, frame: CameraFrame
    ) -> list[PersonDetection2D]:  # pragma: no cover - needs weights
        kwargs: dict[str, Any] = {
            "persist": True,  # keep tracker state between calls
            "tracker": self.cfg.tracker,
            "imgsz": self.cfg.imgsz,
            "conf": self.cfg.person_conf_min,
            "verbose": False,
        }
        kwargs["device"] = self._device
        results = self.model.track(frame.image, **kwargs)
        return parse_pose_results(results[0], self.camera_id, self.cfg.keypoint_conf_min)

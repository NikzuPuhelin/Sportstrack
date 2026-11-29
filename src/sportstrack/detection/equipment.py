"""Stage 3, Stream B: small / fast equipment detection.

Zero-shot COCO classes first (sports ball, tennis racket, baseball bat, skateboard, surfboard,
skis).  For gear COCO lacks (field-hockey sticks, shuttlecocks, lacrosse sticks) fine-tune a
YOLOv8 checkpoint on 200-500 labelled frames, point ``EquipmentConfig.weights`` at it and list its
class names in ``EquipmentConfig.labels`` - no code changes needed.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

import numpy as np

from ..backend.weights import resolve_weights
from ..config import EquipmentConfig
from ..types import CameraFrame, EquipmentDetection2D
from .device import resolve_device
from .pose import _to_numpy


def parse_detect_results(
    result: Any, names: Mapping[int, str], labels: Collection[str], camera_id: str
) -> list[EquipmentDetection2D]:
    """Convert one Ultralytics detection ``Results`` object, keeping only allow-listed labels."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    xyxy = _to_numpy(boxes.xyxy).reshape(-1, 4)
    if len(xyxy) == 0:
        return []
    score = _to_numpy(boxes.conf).reshape(-1)
    cls = _to_numpy(boxes.cls).reshape(-1).astype(int)
    out = []
    for i in range(len(xyxy)):
        label = names.get(int(cls[i]))
        if label in labels:
            out.append(EquipmentDetection2D(camera_id, label, xyxy[i], float(score[i])))
    return out


class YoloEquipmentDetector:
    """High-resolution YOLOv8 (1280 px native input), optionally SAHI-tiled for wide-angle shots."""

    def __init__(self, cfg: EquipmentConfig, camera_id: str):
        self.cfg = cfg
        self.camera_id = camera_id
        self._labels = set(cfg.labels)
        self._device = resolve_device(cfg.device)
        self._sahi_model = None
        self.model = None
        if cfg.use_sahi:
            self._init_sahi()
        else:
            self._init_yolo()

    def _init_yolo(self) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "ultralytics is required for equipment detection: pip install 'sportstrack[models]'"
            ) from e
        self.model = YOLO(resolve_weights(self.cfg.weights))
        names = dict(self.model.names)
        self._class_ids = [i for i, n in names.items() if n in self._labels]
        if not self._class_ids:
            raise ValueError(
                f"none of {sorted(self._labels)} are class names of {self.cfg.weights}: "
                f"{sorted(names.values())}"
            )

    def _init_sahi(self) -> None:  # pragma: no cover - needs weights
        try:
            from sahi import AutoDetectionModel
        except ImportError as e:
            raise ImportError(
                "sahi is required for tiled inference: pip install 'sportstrack[models]'"
            ) from e
        self._sahi_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=resolve_weights(self.cfg.weights),
            confidence_threshold=self.cfg.conf_min,
            device=resolve_device(self.cfg.device),
        )

    def detect(
        self, frame: CameraFrame
    ) -> list[EquipmentDetection2D]:  # pragma: no cover - needs weights
        if self._sahi_model is not None:
            return self._detect_sahi(frame)
        kwargs: dict[str, Any] = {
            "imgsz": self.cfg.imgsz,
            "conf": self.cfg.conf_min,
            "classes": self._class_ids,
            "verbose": False,
        }
        kwargs["device"] = self._device
        result = self.model.predict(frame.image, **kwargs)[0]
        return parse_detect_results(result, self.model.names, self._labels, self.camera_id)

    def _detect_sahi(self, frame: CameraFrame) -> list[EquipmentDetection2D]:  # pragma: no cover
        from sahi.predict import get_sliced_prediction

        pred = get_sliced_prediction(
            frame.image,
            self._sahi_model,
            slice_height=self.cfg.sahi_slice_size,
            slice_width=self.cfg.sahi_slice_size,
            overlap_height_ratio=self.cfg.sahi_overlap_ratio,
            overlap_width_ratio=self.cfg.sahi_overlap_ratio,
            verbose=0,
        )
        out = []
        for op in pred.object_prediction_list:
            if op.category.name in self._labels:
                out.append(
                    EquipmentDetection2D(
                        self.camera_id,
                        op.category.name,
                        np.asarray(op.bbox.to_xyxy(), dtype=float),
                        float(op.score.value),
                    )
                )
        return out

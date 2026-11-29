"""One detection model for any number of cameras.

``YOLO(...).track`` keeps its tracker inside a predictor that owns a private copy of the weights, so
a model per camera costs memory (and start-up time) *per camera* - fine for four cameras, not for
forty.  Here the weights are loaded **once** per file and shared:

* :class:`PoseGroup` detects people with the shared model and gives **every camera its own tracker**
  (BoT-SORT / ByteTrack, with its own camera-motion compensation and IDs).  The cameras of one frame
  set are detected in a single batched forward pass (:meth:`PoseGroup.track_many`) - on a GPU that is
  what makes many cameras affordable.
* :class:`EquipmentGroup` does the same for the ball / racket detector, which keeps no per-camera
  state at all.

:class:`PoseView` and :class:`EquipmentView` are one camera's window on a group and satisfy the
pipeline's ``PoseTracker`` / ``EquipmentDetector`` protocols, so nothing else has to know.  Inference
on the shared model is serialised with a lock (the weights are shared, the pictures are not).

Needs the ``models`` extra.  A tracker setup this module cannot reproduce outside Ultralytics' own
predictor (re-identification, exotic trackers) raises :class:`GroupUnsupportedError`; the caller then
falls back to one :class:`~sportstrack.detection.pose.YoloPoseTracker` per camera.
"""

from __future__ import annotations

import inspect
import logging
import threading
from collections.abc import Callable, Collection, Mapping
from typing import Any

import numpy as np

from ..config import EquipmentConfig, PoseConfig
from ..skeleton import NUM_KEYPOINTS
from ..types import CameraFrame, EquipmentDetection2D, PersonDetection2D
from .device import resolve_device
from .equipment import parse_detect_results
from .pose import _to_numpy

logger = logging.getLogger(__name__)


class GroupUnsupportedError(RuntimeError):
    """This configuration cannot share one model between cameras (use one model per camera)."""


# ----------------------------------------------------------------------------- shared weights

_MODELS: dict[tuple[str, str], tuple[Any, threading.Lock]] = {}
_MODELS_LOCK = threading.Lock()


def shared_model(weights: str, device: str) -> tuple[Any, threading.Lock]:
    """The one loaded copy of ``weights`` on ``device`` and the lock that serialises its use."""
    key = (str(weights), str(device))
    with _MODELS_LOCK:
        if key not in _MODELS:
            try:
                from ultralytics import YOLO
            except ImportError as exc:  # pragma: no cover - depends on the optional extra
                raise ImportError(
                    "ultralytics is required for real inference: pip install 'sportstrack[models]'"
                ) from exc
            logger.info("loading %s once for every camera", weights)
            _MODELS[key] = (YOLO(weights), threading.Lock())
        return _MODELS[key]


def forget_models() -> None:
    """Drop the cached weights (tests, or to hand the memory back)."""
    with _MODELS_LOCK:
        _MODELS.clear()


# ----------------------------------------------------------------------------- trackers


def make_tracker(tracker_cfg: str, device: str) -> Any:  # pragma: no cover - needs ultralytics
    """A fresh tracker of the kind Ultralytics' ``track`` would build from ``tracker_cfg``."""
    try:
        from ultralytics.trackers.track import TRACKER_MAP
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml
    except ImportError as exc:
        raise GroupUnsupportedError(f"cannot reach Ultralytics' trackers ({exc})") from exc
    args = IterableSimpleNamespace(**YAML.load(check_yaml(tracker_cfg)))
    kind = getattr(args, "tracker_type", "")
    if kind not in ("botsort", "bytetrack"):
        raise GroupUnsupportedError(f"tracker type {kind!r} needs a model of its own per camera")
    if getattr(args, "with_reid", False):
        raise GroupUnsupportedError("re-identification needs a model of its own per camera")
    args.device = device
    cls = TRACKER_MAP[kind]
    if "frame_rate" in inspect.signature(cls.__init__).parameters:  # older Ultralytics
        return cls(args=args, frame_rate=30)
    return cls(args=args)


# ----------------------------------------------------------------------------- people


class PoseGroup:
    """People detection + tracking for many cameras on one model (see the module docstring)."""

    def __init__(
        self,
        cfg: PoseConfig,
        *,
        model: Any = None,
        lock: threading.Lock | None = None,
        tracker_factory: Callable[[], Any] | None = None,
    ):
        self.cfg = cfg
        self._device = resolve_device(cfg.device)
        if model is None:
            model, lock = shared_model(cfg.weights, self._device)
        self.model, self._lock = model, lock or threading.Lock()
        self._factory = tracker_factory or (lambda: make_tracker(cfg.tracker, self._device))
        self._factory()  # fail now, not on the first frame, if this setup cannot be shared
        self._trackers: dict[str, Any] = {}
        self._tlock = threading.Lock()
        self.failures: dict[str, int] = {}  # consecutive failed frames per camera

    # ------------------------------------------------------------------ cameras
    def _tracker(self, camera_id: str) -> Any:
        with self._tlock:
            if camera_id not in self._trackers:
                self._trackers[camera_id] = self._factory()
            return self._trackers[camera_id]

    def reset(self, camera_id: str) -> None:
        """Forget the tracks of one camera (a cut in the picture: nobody carries over)."""
        with self._tlock:
            tracker = self._trackers.get(camera_id)
        if tracker is not None:
            tracker.reset()

    def forget(self, camera_id: str) -> None:
        """A camera left: drop its tracker and its failure count."""
        with self._tlock:
            self._trackers.pop(camera_id, None)
        self.failures.pop(camera_id, None)

    @property
    def cameras(self) -> list[str]:
        with self._tlock:
            return list(self._trackers)

    # ------------------------------------------------------------------ detection
    def _predict(self, images: list[np.ndarray]) -> list[Any]:
        with self._lock:
            return list(
                self.model.predict(
                    images,
                    imgsz=self.cfg.imgsz,
                    conf=self.cfg.person_conf_min,
                    batch=len(images),
                    verbose=False,
                    device=self._device,
                )
            )

    def _people(self, camera_id: str, result: Any, image: np.ndarray) -> list[PersonDetection2D]:
        det = result.boxes.cpu().numpy() if getattr(result, "boxes", None) is not None else None
        tracks = self._tracker(camera_id).update(det, image) if det is not None else []
        return assemble_people(result, tracks, camera_id, self.cfg.keypoint_conf_min)

    def track(self, camera_id: str, frame: CameraFrame) -> list[PersonDetection2D]:
        """One camera's people (a batch of one)."""
        (result,) = self._predict([frame.image])
        self.failures[camera_id] = 0
        return self._people(camera_id, result, frame.image)

    def track_many(self, frames: Mapping[str, CameraFrame]) -> dict[str, list[PersonDetection2D]]:
        """The people of every camera of a frame set, detected in one batched pass.

        A camera whose picture cannot be processed contributes nothing for this frame (and is
        counted in :attr:`failures`) instead of costing everybody else their frame."""
        ids = list(frames)
        if not ids:
            return {}
        images = [frames[c].image for c in ids]
        try:
            results = self._predict(images)
        except Exception:
            logger.warning(
                "batched pose inference failed; retrying camera by camera", exc_info=True
            )
            results = []
            for img in images:
                try:
                    results.append(self._predict([img])[0])
                except Exception:
                    results.append(None)
        out: dict[str, list[PersonDetection2D]] = {}
        for cid, img, result in zip(ids, images, results, strict=True):
            try:
                if result is None:
                    raise RuntimeError("inference failed")
                out[cid] = self._people(cid, result, img)
                self.failures[cid] = 0
            except Exception as exc:
                self.failures[cid] = self.failures.get(cid, 0) + 1
                logger.warning("pose/%s failed (%d in a row): %r", cid, self.failures[cid], exc)
                out[cid] = []
        return out


def assemble_people(
    result: Any, tracks: Any, camera_id: str, keypoint_conf_min: float = 0.5
) -> list[PersonDetection2D]:
    """People from a detection ``result`` and a tracker's output rows
    ``[x1, y1, x2, y2, id, score, class, detection index]``."""
    kps = getattr(result, "keypoints", None)
    if len(tracks) == 0 or kps is None:
        return []
    tracks = np.atleast_2d(np.asarray(tracks, dtype=float))
    xy = _to_numpy(kps.xy).reshape(-1, NUM_KEYPOINTS, 2)
    conf = (
        np.ones(xy.shape[:2])
        if getattr(kps, "conf", None) is None
        else _to_numpy(kps.conf).reshape(-1, NUM_KEYPOINTS)
    )
    conf = np.where(conf >= keypoint_conf_min, conf, 0.0)
    out = []
    for row in tracks:
        i = int(row[-1])  # which detection this track follows
        out.append(
            PersonDetection2D(
                camera_id=camera_id,
                local_track_id=int(row[4]),
                bbox_xyxy=row[:4].copy(),
                score=float(row[5]),
                keypoints=np.concatenate([xy[i], conf[i][:, None]], axis=1),
            )
        )
    return out


class PoseView:
    """One camera's window on a :class:`PoseGroup` (a ``PoseTracker``)."""

    def __init__(self, group: PoseGroup, camera_id: str):
        self.group, self.camera_id = group, camera_id

    def track(self, frame: CameraFrame) -> list[PersonDetection2D]:
        return self.group.track(self.camera_id, frame)

    def reset(self) -> None:
        self.group.reset(self.camera_id)


# ----------------------------------------------------------------------------- equipment


class EquipmentGroup:
    """Ball / racket detection for many cameras on one model (it keeps no per-camera state)."""

    def __init__(
        self,
        cfg: EquipmentConfig,
        *,
        model: Any = None,
        lock: threading.Lock | None = None,
    ):
        if cfg.use_sahi:
            raise GroupUnsupportedError("tiled (SAHI) inference runs per camera")
        self.cfg = cfg
        self._device = resolve_device(cfg.device)
        if model is None:
            model, lock = shared_model(cfg.weights, self._device)
        self.model, self._lock = model, lock or threading.Lock()
        self._labels: Collection[str] = set(cfg.labels)
        names = dict(self.model.names)
        self._class_ids = [i for i, n in names.items() if n in self._labels]
        if not self._class_ids:
            raise ValueError(
                f"none of {sorted(self._labels)} are class names of {cfg.weights}: "
                f"{sorted(names.values())}"
            )
        self.failures: dict[str, int] = {}

    def _predict(self, images: list[np.ndarray]) -> list[Any]:
        with self._lock:
            return list(
                self.model.predict(
                    images,
                    imgsz=self.cfg.imgsz,
                    conf=self.cfg.conf_min,
                    classes=self._class_ids,
                    batch=len(images),
                    verbose=False,
                    device=self._device,
                )
            )

    def detect(self, camera_id: str, frame: CameraFrame) -> list[EquipmentDetection2D]:
        (result,) = self._predict([frame.image])
        self.failures[camera_id] = 0
        return parse_detect_results(result, self.model.names, self._labels, camera_id)

    def detect_many(
        self, frames: Mapping[str, CameraFrame]
    ) -> dict[str, list[EquipmentDetection2D]]:
        ids = list(frames)
        if not ids:
            return {}
        images = [frames[c].image for c in ids]
        try:
            results: list[Any] = self._predict(images)
        except Exception:
            logger.warning(
                "batched equipment inference failed; retrying camera by camera", exc_info=True
            )
            results = []
            for img in images:
                try:
                    results.append(self._predict([img])[0])
                except Exception:
                    results.append(None)
        out: dict[str, list[EquipmentDetection2D]] = {}
        for cid, result in zip(ids, results, strict=True):
            if result is None:
                self.failures[cid] = self.failures.get(cid, 0) + 1
                out[cid] = []
                continue
            self.failures[cid] = 0
            out[cid] = parse_detect_results(result, self.model.names, self._labels, cid)
        return out

    def forget(self, camera_id: str) -> None:
        self.failures.pop(camera_id, None)


class EquipmentView:
    """One camera's window on an :class:`EquipmentGroup` (an ``EquipmentDetector``)."""

    def __init__(self, group: EquipmentGroup, camera_id: str):
        self.group, self.camera_id = group, camera_id

    def detect(self, frame: CameraFrame) -> list[EquipmentDetection2D]:
        return self.group.detect(self.camera_id, frame)

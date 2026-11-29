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
on a model is serialised (the weights are shared, the pictures are not) - unless the group was given
**replicas**: copies of the model that predict at the same time, which is how a CPU keeps all its cores busy
(see :class:`ModelPool` and :meth:`PoseGroup.infer_many`).  The prediction itself can run in bfloat16 on a
CPU that is fast at it (:mod:`.runtime`), and pictures of different sizes are never batched together.

Needs the ``models`` extra.  A tracker setup this module cannot reproduce outside Ultralytics' own
predictor (re-identification, exotic trackers) raises :class:`GroupUnsupportedError`; the caller then
falls back to one :class:`~sportstrack.detection.pose.YoloPoseTracker` per camera.
"""

from __future__ import annotations

import contextlib
import copy
import inspect
import logging
import queue
import threading
from collections.abc import Callable, Collection, Iterator, Mapping
from typing import Any

import numpy as np

from ..backend.weights import resolve_weights
from ..config import EquipmentConfig, PoseConfig
from ..skeleton import NUM_KEYPOINTS
from ..types import CameraFrame, EquipmentDetection2D, PersonDetection2D
from .device import resolve_device
from .equipment import parse_detect_results
from .pose import _to_numpy
from .runtime import (
    choose_precision,
    group_by_shape,
    half_kwargs,
    inference_context,
    time_predictions,
)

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
            _MODELS[key] = (YOLO(resolve_weights(weights)), threading.Lock())
        return _MODELS[key]


def forget_models() -> None:
    """Drop the cached weights (tests, or to hand the memory back)."""
    with _MODELS_LOCK:
        _MODELS.clear()
        _POOLS.clear()


class ModelPool:
    """Copies of one model that can predict at the same time.  A thread leases a copy for as long as it
    predicts (:meth:`lease`) and waits when all of them are busy; a pool of one is a lock."""

    def __init__(self, models: list[Any], grow: Callable[[], Any] | None = None):
        self._free: queue.Queue[Any] = queue.Queue()
        self._grow, self._lock = grow, threading.Lock()
        self.size = 0
        for model in models:
            self._add(model)

    def _add(self, model: Any) -> None:
        self.size += 1
        self._free.put(model)

    def first(self) -> Any:
        """A model of the pool, for what every copy has in common (class names ...)."""
        with self.lease() as model:
            return model

    def grow_to(self, n: int) -> None:
        """At least ``n`` copies (more are made from the first, which is never taken away)."""
        with self._lock:
            while self._grow is not None and self.size < n:
                self._add(self._grow())

    @contextlib.contextmanager
    def lease(self) -> Iterator[Any]:
        model = self._free.get()
        try:
            yield model
        finally:
            self._free.put(model)


_POOLS: dict[tuple[str, str], ModelPool] = {}


def _clone(model: Any) -> Any:
    """Another handle on the same weights with a predictor (and so a fused copy of the network) of its
    own: Ultralytics sets that up on first use, so a copy made before the first use gets its own."""
    twin = copy.copy(model)
    twin.predictor = None
    return twin


def shared_pool(weights: str, device: str, replicas: int = 1) -> ModelPool:
    """The pool of ``weights`` on ``device`` with at least ``replicas`` copies; every group that asks for
    the same weights leases from the same pool.  The weights are read from disk once."""
    key = (str(weights), str(device))
    base, _lock = shared_model(weights, device)
    with _MODELS_LOCK:
        pool = _POOLS.get(key)
        if pool is None:
            pool = _POOLS[key] = ModelPool([base], grow=lambda: _clone(base))
    pool.grow_to(max(1, int(replicas)))
    return pool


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


class _Predictor:
    """What :class:`PoseGroup` and :class:`EquipmentGroup` share: a pool of models, the precision they run
    in, and predictions that never batch pictures of different sizes."""

    cfg: Any
    _device: str

    def _setup(
        self,
        weights: str,
        imgsz: int,
        model: Any,
        lock: threading.Lock | None,
        replicas: int,
        precision: str,
        probe_kwargs: dict[str, Any],
    ) -> None:
        self._kwargs = {"imgsz": imgsz, "verbose": False, "device": self._device, **probe_kwargs}
        self._ext_lock = (
            lock if model is not None else None
        )  # (an injected model brings its own lock)
        if isinstance(model, ModelPool):  # replicas handed in (tests, or a pool made elsewhere)
            self._pool = model
        elif model is not None:
            self._pool = ModelPool([model])
        else:
            self._pool = shared_pool(weights, self._device, replicas)
        self._precision = "fp32"
        self._bf16_worked = False  # (a prediction in bfloat16 has gone through)
        self._extra = half_kwargs(self._device, precision)

        def probe(which: str) -> float:
            size = min(
                imgsz, 640
            )  # (the ratio of the two does not depend on the size: a small one is quick)
            dummy = np.zeros((int(size * 0.6) // 32 * 32 or 32, size, 3), np.uint8)
            kwargs = {**self._kwargs, "imgsz": size}
            with self._pool.lease() as m, inference_context(which, self._device):
                return time_predictions(lambda: m.predict(dummy, **kwargs), runs=2)

        self._precision = choose_precision(
            precision, self._device, probe, (weights, self._device, imgsz)
        )

    @property
    def precision(self) -> str:
        """``"bf16"`` or ``"fp32"``: what the models run in."""
        return self._precision

    @property
    def replicas(self) -> int:
        """How many pictures can be predicted at the same time."""
        return self._pool.size

    def _predict_batch(self, images: list[np.ndarray]) -> list[Any]:
        """One batch of pictures of one size."""
        try:
            return self._predict_batch_as(images, self._precision)
        except Exception:
            if self._precision != "bf16" or self._bf16_worked:
                raise
            # bfloat16 was chosen but this machine cannot run it: carry on in float32
            logger.warning("bfloat16 prediction failed; using float32", exc_info=True)
            self._precision = "fp32"
            return self._predict_batch_as(images, "fp32")

    def _predict_batch_as(self, images: list[np.ndarray], precision: str) -> list[Any]:
        with contextlib.ExitStack() as stack:
            if self._ext_lock is not None:
                stack.enter_context(self._ext_lock)
            model = stack.enter_context(self._pool.lease())
            stack.enter_context(inference_context(precision, self._device))
            out = list(model.predict(images, batch=len(images), **self._kwargs, **self._extra))
        self._bf16_worked = self._bf16_worked or precision == "bf16"
        return out

    def _predict(self, images: list[np.ndarray]) -> list[Any]:
        """Results in the order of ``images``; pictures of one size share a batch, others never do."""
        out: list[Any] = [None] * len(images)
        for idx in group_by_shape(images):
            for i, result in zip(idx, self._predict_batch([images[i] for i in idx]), strict=True):
                out[i] = result
        return out

    def _predict_safely(self, images: list[np.ndarray], what: str) -> list[Any | None]:
        """:meth:`_predict`; if a batch fails, every picture on its own, and ``None`` for one that cannot be
        predicted - one bad picture never costs the other cameras their frame."""
        try:
            return self._predict(images)
        except Exception:
            logger.warning(
                "batched %s inference failed; retrying camera by camera", what, exc_info=True
            )
        results: list[Any | None] = []
        for img in images:
            try:
                results.append(self._predict([img])[0])
            except Exception:
                results.append(None)
        return results


class PoseGroup(_Predictor):
    """People detection + tracking for many cameras on one model (see the module docstring)."""

    def __init__(
        self,
        cfg: PoseConfig,
        *,
        model: Any = None,
        lock: threading.Lock | None = None,
        tracker_factory: Callable[[], Any] | None = None,
        replicas: int = 1,
        precision: str = "fp32",
    ):
        self.cfg = cfg
        self._device = resolve_device(cfg.device)
        self._setup(
            cfg.weights, cfg.imgsz, model, lock, replicas, precision, {"conf": cfg.person_conf_min}
        )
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
    def _people(self, camera_id: str, result: Any, image: np.ndarray) -> list[PersonDetection2D]:
        det = result.boxes.cpu().numpy() if getattr(result, "boxes", None) is not None else None
        tracks = self._tracker(camera_id).update(det, image) if det is not None else []
        return assemble_people(result, tracks, camera_id, self.cfg.keypoint_conf_min)

    def track(self, camera_id: str, frame: CameraFrame) -> list[PersonDetection2D]:
        """One camera's people (a batch of one)."""
        (result,) = self._predict([frame.image])
        self.failures[camera_id] = 0
        return self._people(camera_id, result, frame.image)

    def infer_many(self, frames: Mapping[str, CameraFrame]) -> dict[str, Any | None]:
        """The raw detections of every camera of a frame set (``None`` for a picture that could not be
        predicted).  This is the half of :meth:`track_many` that holds no per-camera state: any number of
        threads may call it at the same time, up to the number of :attr:`replicas`."""
        ids = list(frames)
        if not ids:
            return {}
        results = self._predict_safely([frames[c].image for c in ids], "pose")
        return dict(zip(ids, results, strict=True))

    def associate_many(
        self, frames: Mapping[str, CameraFrame], raw: Mapping[str, Any | None]
    ) -> dict[str, list[PersonDetection2D]]:
        """Give raw detections their track IDs: every camera's tracker takes in its frame.  Frames of one
        camera must arrive here in the order they were taken."""
        out: dict[str, list[PersonDetection2D]] = {}
        for cid, frame in frames.items():
            try:
                result = raw.get(cid)
                if result is None:
                    raise RuntimeError("inference failed")
                out[cid] = self._people(cid, result, frame.image)
                self.failures[cid] = 0
            except Exception as exc:
                self.failures[cid] = self.failures.get(cid, 0) + 1
                logger.warning("pose/%s failed (%d in a row): %r", cid, self.failures[cid], exc)
                out[cid] = []
        return out

    def track_many(self, frames: Mapping[str, CameraFrame]) -> dict[str, list[PersonDetection2D]]:
        """The people of every camera of a frame set, detected in batched passes.

        A camera whose picture cannot be processed contributes nothing for this frame (and is
        counted in :attr:`failures`) instead of costing everybody else their frame."""
        return self.associate_many(frames, self.infer_many(frames))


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


class EquipmentGroup(_Predictor):
    """Ball / racket detection for many cameras on one model (it keeps no per-camera state)."""

    def __init__(
        self,
        cfg: EquipmentConfig,
        *,
        model: Any = None,
        lock: threading.Lock | None = None,
        replicas: int = 1,
        precision: str = "fp32",
    ):
        if cfg.use_sahi:
            raise GroupUnsupportedError("tiled (SAHI) inference runs per camera")
        self.cfg = cfg
        self._device = resolve_device(cfg.device)
        if model is None:
            model, _ = shared_model(cfg.weights, self._device)  # the class names, before the pool
            names = dict(model.names)
            model = None
        else:
            first = model.first() if isinstance(model, ModelPool) else model
            names = dict(first.names)
        self._labels: Collection[str] = set(cfg.labels)
        self._class_ids = [i for i, n in names.items() if n in self._labels]
        if not self._class_ids:
            raise ValueError(
                f"none of {sorted(self._labels)} are class names of {cfg.weights}: "
                f"{sorted(names.values())}"
            )
        self._names = names
        self._setup(
            cfg.weights,
            cfg.imgsz,
            model,
            lock,
            replicas,
            precision,
            {"conf": cfg.conf_min, "classes": self._class_ids},
        )
        self.failures: dict[str, int] = {}

    def detect(self, camera_id: str, frame: CameraFrame) -> list[EquipmentDetection2D]:
        (result,) = self._predict([frame.image])
        self.failures[camera_id] = 0
        return parse_detect_results(result, self._names, self._labels, camera_id)

    def detect_many(
        self, frames: Mapping[str, CameraFrame]
    ) -> dict[str, list[EquipmentDetection2D]]:
        """The balls, rackets ... of every camera of a frame set.  Holds no per-camera state: any number of
        threads may call it at the same time, up to the number of :attr:`replicas`."""
        ids = list(frames)
        if not ids:
            return {}
        results = self._predict_safely([frames[c].image for c in ids], "equipment")
        out: dict[str, list[EquipmentDetection2D]] = {}
        for cid, result in zip(ids, results, strict=True):
            if result is None:
                self.failures[cid] = self.failures.get(cid, 0) + 1
                out[cid] = []
                continue
            self.failures[cid] = 0
            out[cid] = parse_detect_results(result, self._names, self._labels, cid)
        return out

    def forget(self, camera_id: str) -> None:
        self.failures.pop(camera_id, None)


class EquipmentView:
    """One camera's window on an :class:`EquipmentGroup` (an ``EquipmentDetector``)."""

    def __init__(self, group: EquipmentGroup, camera_id: str):
        self.group, self.camera_id = group, camera_id

    def detect(self, frame: CameraFrame) -> list[EquipmentDetection2D]:
        return self.group.detect(self.camera_id, frame)

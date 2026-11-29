"""Tracking without calibration: per-camera 2D pose / equipment detection on live frames.

The 3D pipeline needs every camera calibrated into one world frame.  Until that is done - or when
only a single camera is connected - this pipeline still detects and tracks in each view
(camera-local track IDs, pixel coordinates, image-plane joint angles), draws it over the live
picture and writes the same kind of tracking log, with ``"mode": "2d"``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

import cv2
import numpy as np

from ..bench import RunSummary, StageTimer
from ..config import Config
from ..detection.base import EquipmentDetector, PoseTracker
from ..export import Exporter
from ..fanout import CameraFailureError, CameraFanout
from ..types import CameraObservations2D, FrameResult2D, FrameSource, SyncedFrameSet
from ..viz.overlay2d import render_overlay_2d
from .output import FOCUS_WIDTH, OutputHub

logger = logging.getLogger(__name__)


class Live2DPipeline:
    def __init__(
        self,
        cfg: Config,
        source: FrameSource,
        pose_trackers: Mapping[str, PoseTracker],
        equipment_detectors: Mapping[str, EquipmentDetector],
        exporter: Exporter,
        hub: OutputHub,
    ):
        if set(pose_trackers) != set(equipment_detectors):
            raise ValueError("pose trackers and equipment detectors disagree on the camera set")
        self.cfg, self.source = cfg, source
        self.pose_trackers, self.equipment_detectors = (
            dict(pose_trackers),
            dict(equipment_detectors),
        )
        self._det_lock = threading.Lock()  # cameras come and go while frames are processed
        self.exporter, self.hub = exporter, hub
        self.fanout = CameraFanout(cfg.runtime.workers, cfg.runtime.max_camera_failures)
        self.timer = StageTimer()
        self._tracks: set[tuple[str, int]] = set()

    # ------------------------------------------------------------------ cameras joining / leaving
    def add_camera(self, camera_id: str, pose: PoseTracker, equipment: EquipmentDetector) -> None:
        """Start tracking a camera that connected while the session runs."""
        with self._det_lock:
            self.pose_trackers[camera_id] = pose
            self.equipment_detectors[camera_id] = equipment

    def forget(self, camera_id: str) -> None:
        """Let go of a camera and everything its trackers remember (the track IDs it already
        produced stay counted in the run summary: they were real tracks of this session)."""
        with self._det_lock:
            gone = (
                self.pose_trackers.pop(camera_id, None),
                self.equipment_detectors.pop(camera_id, None),
            )
        for detector in gone:
            group = getattr(detector, "group", None)
            if group is not None:
                group.forget(camera_id)

    def _detect(
        self,
        stage: str,
        frames: Mapping[str, Any],
        detectors: Mapping[str, Any],
        one: str,
        many: str,
    ):
        """Run a detector stage over the cameras of a frame set.  Cameras that share one model
        (views of a ``PoseGroup`` / ``EquipmentGroup``) are detected in a single batched pass; any
        other detector runs per camera through the fan-out (threads, failure isolation)."""
        groups = {
            id(g): g for d in detectors.values() if (g := getattr(d, "group", None)) is not None
        }
        if len(groups) == 1 and all(
            getattr(d, "group", None) is not None for d in detectors.values()
        ):
            group = next(iter(groups.values()))
            out = getattr(group, many)(frames)
            worst = max((group.failures.get(cid, 0) for cid in frames), default=0)
            if worst >= self.cfg.runtime.max_camera_failures:
                raise CameraFailureError(f"{stage} failed {worst} consecutive frames on a camera")
            return out
        return self.fanout.run(stage, frames, lambda cid, f: getattr(detectors[cid], one)(f))

    def process(self, synced: SyncedFrameSet) -> FrameResult2D:
        timer = self.timer
        with self._det_lock:
            frames = {
                cid: f
                for cid, f in synced.frames.items()
                if cid in self.pose_trackers  # a camera being removed may still have a frame
            }
            pose, equipment = dict(self.pose_trackers), dict(self.equipment_detectors)
        if not frames:  # every camera of this set has just been let go of
            return FrameResult2D(synced.index, synced.timestamp, {})
        with timer.stage("3a_pose"):
            people = self._detect("pose", frames, pose, "track", "track_many")
        with timer.stage("3b_equipment"):
            equip = self._detect("equipment", frames, equipment, "detect", "detect_many")
        result = FrameResult2D(
            synced.index,
            synced.timestamp,
            {cid: CameraObservations2D(people.get(cid, []), equip.get(cid, [])) for cid in frames},
        )
        for cid, dets in people.items():
            self._tracks.update((cid, d.local_track_id) for d in dets if d.local_track_id >= 0)
        with timer.stage("5c_export"):
            self.exporter.write(result)
        with timer.stage("5d_visualise"):
            tiles: dict[str, np.ndarray | None] = dict.fromkeys(self.hub.camera_ids)
            for cid, frame in frames.items():
                obs = result.cameras[cid]
                tiles[cid] = render_overlay_2d(
                    frame.image, cid, obs.people, obs.equipment, synced.timestamp
                )
            n_people = max((len(o.people) for o in result.cameras.values()), default=0)
            n_objects = sum(len(o.equipment) for o in result.cameras.values())
            focus_tile = tiles.get(self.hub.focus) if self.hub.focus else None
            if focus_tile is not None and focus_tile.shape[1] > FOCUS_WIDTH:
                k = FOCUS_WIDTH / focus_tile.shape[1]
                focus_tile = cv2.resize(
                    focus_tile,
                    (FOCUS_WIDTH, round(focus_tile.shape[0] * k)),
                    interpolation=cv2.INTER_AREA,
                )
            self.hub.submit(
                tiles,
                synced.timestamp,
                [f"people {n_people}", f"objects {n_objects}", "2D"],
                focus_tile=focus_tile,
            )
        return result

    def run(
        self,
        max_frames: int | None = None,
        on_frame: Callable[[FrameResult2D], None] | None = None,
    ) -> RunSummary:
        start = time.perf_counter()
        n = 0
        try:
            for synced in self.source:
                if max_frames is not None and n >= max_frames:
                    break
                result = self.process(synced)
                n += 1
                if on_frame is not None:
                    on_frame(result)
                every = self.cfg.runtime.log_every_frames
                if every and n % every == 0:
                    logger.info(
                        "processed %d frames (%.1f fps)", n, n / (time.perf_counter() - start)
                    )
        finally:
            self.close()
        wall = time.perf_counter() - start
        return RunSummary(
            frames=n,
            wall_s=wall,
            fps=n / wall if wall > 0 else 0.0,
            stage_ms_mean=self.timer.mean_ms(),
            unique_player_ids=len(self._tracks),  # distinct (camera, local track) pairs in 2D
        )

    def close(self) -> None:
        self.fanout.close()
        for closer in (self.source.close, self.exporter.close, self.hub.close):
            closer()

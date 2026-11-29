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
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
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


@dataclass
class _Inferred:
    """What the models made of one frame set: ``people`` are the raw detections when ``pose_group`` is
    set (its trackers still have to take them in, in order) and the finished people otherwise."""

    people: Any
    equipment: Any
    pose_group: Any = None
    equipment_ran: frozenset = frozenset()  # the cameras the object detector looked at


class Live2DPipeline:
    """Per-camera 2D tracking of live frame sets.

    With ``workers > 1`` and the cameras' pose detectors being views of one shared model
    (:class:`~sportstrack.detection.PoseGroup`) several frame sets are *inferred at the same time* on
    ``workers`` threads - each on a copy of the models of its own - while one thread takes the results in
    the order the frames were taken: the cameras' trackers, the log and the picture.  A worker takes the next
    frame set only when it is free, so what it works on is the newest picture the cameras have.  This is what
    keeps every core of a CPU busy: the cores of a CPU scale far better across pictures than inside one."""

    def __init__(
        self,
        cfg: Config,
        source: FrameSource,
        pose_trackers: Mapping[str, PoseTracker],
        equipment_detectors: Mapping[str, EquipmentDetector],
        exporter: Exporter,
        hub: OutputHub,
        workers: int = 1,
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
        self.workers = max(1, int(workers))
        self.fanout = CameraFanout(cfg.runtime.workers, cfg.runtime.max_camera_failures)
        self.timer = StageTimer()
        self._tracks: set[tuple[str, int]] = set()
        self._pulled = 0
        self._eq_seen: dict[str, int] = {}  # pictures seen per camera, for equipment.every_n_frames
        self._last_equip: dict[
            str, list
        ] = {}  # what was last found, drawn on the pictures in between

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
        self._eq_seen.pop(camera_id, None)
        self._last_equip.pop(camera_id, None)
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

    # ------------------------------------------------------------------ one frame set
    def _snapshot(self, synced: SyncedFrameSet) -> tuple[dict, dict, dict]:
        """The cameras of the set that are still ours, and the detectors of every camera as they are now."""
        with self._det_lock:
            frames = {
                cid: f
                for cid, f in synced.frames.items()
                if cid in self.pose_trackers  # a camera being removed may still have a frame
            }
            return frames, dict(self.pose_trackers), dict(self.equipment_detectors)

    def _equipment_due(self, frames: Mapping[str, Any]) -> frozenset:
        """The cameras whose picture of this set gets the object detector (``equipment.every_n_frames``).
        Called once per set, in the order the sets were taken."""
        every = max(1, self.cfg.equipment.every_n_frames)
        due = set()
        for cid in frames:
            seen = self._eq_seen.get(cid, 0)
            self._eq_seen[cid] = seen + 1
            if seen % every == 0:
                due.add(cid)
        return frozenset(due)

    def _pose_group(self, pose: Mapping[str, Any]) -> Any:
        """The one :class:`PoseGroup` all of ``pose`` are views of, or ``None``."""
        groups = {id(g): g for d in pose.values() if (g := getattr(d, "group", None)) is not None}
        if len(groups) == 1 and all(getattr(d, "group", None) is not None for d in pose.values()):
            return next(iter(groups.values()))
        return None

    def _infer(
        self,
        frames: Mapping[str, Any],
        pose: Mapping,
        equipment: Mapping,
        due: frozenset | None = None,
    ) -> _Inferred:
        """Run the models on the frames.  May run on any thread, several at once (see the class)."""
        timer = self.timer
        group = self._pose_group(pose) if self.workers > 1 else None
        if self.workers > 1 and group is None and pose:
            # (the session only asks for parallel inference when the pose model is shared)
            raise RuntimeError("inferring frame sets in parallel needs the shared pose model")
        with timer.stage("3a_pose"):
            if group is not None:
                people: Any = group.infer_many(frames)
            else:
                people = self._detect("pose", frames, pose, "track", "track_many")
        looked = {c: f for c, f in frames.items() if due is None or c in due}
        with timer.stage("3b_equipment"):
            equip = self._detect("equipment", looked, equipment, "detect", "detect_many")
        return _Inferred(people, equip, group, frozenset(looked))

    def _finish(
        self, synced: SyncedFrameSet, frames: Mapping[str, Any], inferred: _Inferred
    ) -> FrameResult2D:
        """Everything that must happen in the order the frames were taken: the trackers, the log, the picture."""
        timer = self.timer
        people, equip = inferred.people, inferred.equipment
        if inferred.pose_group is not None:
            with self._det_lock:  # a camera let go of meanwhile gets no tracker made for it again
                frames = {cid: f for cid, f in frames.items() if cid in self.pose_trackers}
            with timer.stage("3c_tracks"):
                people = inferred.pose_group.associate_many(frames, people)
            worst = max((inferred.pose_group.failures.get(cid, 0) for cid in frames), default=0)
            if worst >= self.cfg.runtime.max_camera_failures:
                raise CameraFailureError(f"pose failed {worst} consecutive frames on a camera")
        ran = inferred.equipment_ran
        result = FrameResult2D(
            synced.index,
            synced.timestamp,
            {
                cid: CameraObservations2D(
                    people.get(cid, []), equip.get(cid, []), equipment_checked=cid in ran
                )
                for cid in frames
            },
            camera_timestamps={cid: f.timestamp for cid, f in frames.items()},
        )
        for cid in (
            ran & result.cameras.keys()
        ):  # (a camera let go of meanwhile is no longer in the result)
            self._last_equip[cid] = result.cameras[cid].equipment
        for cid, dets in people.items():
            self._tracks.update((cid, d.local_track_id) for d in dets if d.local_track_id >= 0)
        with timer.stage("5c_export"):
            self.exporter.write(result)
        with timer.stage("5d_visualise"):
            tiles: dict[str, np.ndarray | None] = dict.fromkeys(self.hub.camera_ids)
            for cid, frame in frames.items():
                obs = result.cameras[cid]
                # on a picture the object detector skipped, what it found last is still drawn
                drawn = obs.equipment if obs.equipment_checked else self._last_equip.get(cid, [])
                tiles[cid] = render_overlay_2d(
                    frame.image, cid, obs.people, drawn, synced.timestamp
                )
            n_people = max((len(o.people) for o in result.cameras.values()), default=0)
            n_objects = sum(
                len(o.equipment if o.equipment_checked else self._last_equip.get(c, []))
                for c, o in result.cameras.items()
            )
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

    def process(self, synced: SyncedFrameSet) -> FrameResult2D:
        """One frame set, start to finish on this thread."""
        frames, pose, equipment = self._snapshot(synced)
        if not frames:  # every camera of this set has just been let go of
            return FrameResult2D(synced.index, synced.timestamp, {})
        due = self._equipment_due(frames)
        return self._finish(synced, frames, self._infer(frames, pose, equipment, due))

    # ------------------------------------------------------------------ running
    def _results_in_turn(self, max_frames: int | None) -> Iterator[FrameResult2D]:
        """The frame sets one after the other, each start to finish on this thread."""
        for synced in self.source:
            if max_frames is not None and self._pulled >= max_frames:
                break
            self._pulled += 1
            yield self.process(synced)

    def _results_in_parallel(self, max_frames: int | None) -> Iterator[FrameResult2D]:
        """Frame sets inferred on ``workers`` threads at the same time, finished here in the order
        they were taken (see the class)."""
        it = iter(self.source)
        pull_lock = threading.Lock()  # one thread at a time asks the cameras for the next set
        cond = threading.Condition()
        done: dict[
            int, tuple[SyncedFrameSet, dict, Any]
        ] = {}  # sequence number -> its inferred set
        state = {"pulled": 0, "finished": 0, "exhausted": False, "stop": False}
        ahead = self.workers + 2  # sets inferred and not yet finished: more would only grow stale

        def worker() -> None:
            while True:
                with pull_lock:
                    with cond:
                        while state["pulled"] - state["finished"] >= ahead and not state["stop"]:
                            cond.wait(0.05)
                        if state["stop"] or state["exhausted"]:
                            return
                        if max_frames is not None and state["pulled"] >= max_frames:
                            state["exhausted"] = True
                            cond.notify_all()
                            return
                    try:
                        synced = next(
                            it
                        )  # waits for pictures; the newest ones, as a worker is free
                    except StopIteration:
                        with cond:
                            state["exhausted"] = True
                            cond.notify_all()
                        return
                    except (
                        BaseException
                    ) as exc:  # the source failed: the finishing thread re-raises it
                        with cond:
                            state["exhausted"] = True
                            done[state["pulled"]] = (None, {}, exc)  # type: ignore[assignment]
                            state["pulled"] += 1
                            cond.notify_all()
                        return
                    frames, pose, equipment = self._snapshot(synced)
                    due = self._equipment_due(frames)  # (in the order the sets were taken)
                    with cond:
                        seq = state["pulled"]
                        state["pulled"] += 1
                outcome: Any
                try:
                    outcome = self._infer(frames, pose, equipment, due) if frames else None
                except BaseException as exc:  # (re-raised in order by the finishing thread)
                    outcome = exc
                with cond:
                    done[seq] = (synced, frames, outcome)
                    cond.notify_all()

        threads = [
            threading.Thread(target=worker, name=f"infer-{i}", daemon=True)
            for i in range(self.workers)
        ]
        for t in threads:
            t.start()
        try:
            nxt = 0
            while True:
                with cond:
                    while nxt not in done and not (state["exhausted"] and nxt >= state["pulled"]):
                        cond.wait(0.05)
                    item = done.pop(nxt, None)
                if item is None:
                    return  # every set that was taken has been finished
                synced, frames, outcome = item
                nxt += 1
                if isinstance(outcome, BaseException):
                    raise outcome
                if outcome is None:  # every camera of this set was let go of while it waited
                    result = FrameResult2D(synced.index, synced.timestamp, {})
                else:
                    result = self._finish(synced, frames, outcome)
                with cond:
                    state["finished"] = nxt
                    cond.notify_all()
                yield result
        finally:
            with cond:
                state["stop"] = True
                cond.notify_all()
            self.source.close()  # lets a worker that waits for pictures go
            for t in threads:
                t.join(timeout=10)

    def run(
        self,
        max_frames: int | None = None,
        on_frame: Callable[[FrameResult2D], None] | None = None,
    ) -> RunSummary:
        start = time.perf_counter()
        n = 0
        self._pulled = 0
        try:
            results = (
                self._results_in_parallel(max_frames)
                if self.workers > 1
                else self._results_in_turn(max_frames)
            )
            for result in results:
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

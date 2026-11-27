"""End-to-end orchestration of the five pipeline stages.

All collaborators are injected, so the same orchestrator runs real videos + YOLO
(:func:`build_pipeline_from_rig`) or a synthetic scene with fake detectors
(:func:`build_synthetic_pipeline`).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypeVar

import numpy as np

from .bench import RunSummary, StageTimer
from .calibration import CameraModel
from .config import Config
from .detection.base import AppearanceEncoder, EquipmentDetector, PoseTracker
from .export import Exporter, build_exporters, build_metadata
from .filtering import EquipmentTracker3D, SkeletonSmoother
from .fusion import EquipmentFuser, PlayerFuser
from .ingest.subframe import SubFrameCorrector
from .kinematics import InteractionDetector, KinematicsEngine
from .types import CameraFrame, FrameResult, FrameSource, SyncedFrameSet
from .viz import NullViewer, OverlayWriter, Viewer3D, make_viewer

logger = logging.getLogger(__name__)
T = TypeVar("T")


class CameraFailureError(RuntimeError):
    """A camera's detector failed too many frames in a row; the run cannot continue sensibly."""


class TrackingPipeline:
    def __init__(
        self,
        cfg: Config,
        cameras: Mapping[str, CameraModel],
        source: FrameSource,
        pose_trackers: Mapping[str, PoseTracker],
        equipment_detectors: Mapping[str, EquipmentDetector],
        exporter: Exporter,
        *,
        encoder: AppearanceEncoder | None = None,
        viewer: Viewer3D | None = None,
        overlay: OverlayWriter | None = None,
    ):
        missing = set(cameras) ^ set(pose_trackers) | set(cameras) ^ set(equipment_detectors)
        if missing:
            raise ValueError(
                f"cameras, pose trackers and equipment detectors disagree on: {sorted(missing)}"
            )
        self.cfg, self.cameras, self.source = cfg, dict(cameras), source
        self.pose_trackers, self.equipment_detectors = (
            dict(pose_trackers),
            dict(equipment_detectors),
        )
        self.exporter, self.encoder = exporter, encoder
        self.viewer: Viewer3D = viewer or NullViewer()
        self.overlay = overlay

        self.player_fuser = PlayerFuser(cfg.fusion, self.cameras)
        self.equipment_fuser = EquipmentFuser(cfg.fusion, self.cameras)
        self.equipment_tracker = EquipmentTracker3D(cfg.filtering)
        self.smoother = SkeletonSmoother(cfg.filtering)
        self.kinematics = KinematicsEngine(cfg.kinematics)
        self.interactions = InteractionDetector(cfg.interactions)
        self.timer = StageTimer()
        self.subframe = (
            SubFrameCorrector(cfg.sync.subframe_max_alpha)
            if cfg.sync.subframe_interpolation
            else None
        )
        self._failures: dict[tuple[str, str], int] = {}
        self._pool = (
            ThreadPoolExecutor(max_workers=cfg.runtime.workers, thread_name_prefix="cam")
            if cfg.runtime.workers > 1
            else None
        )

    # ------ per-camera fan-out
    def _per_camera(
        self,
        stage: str,
        frames: Mapping[str, CameraFrame],
        fn: Callable[[str, CameraFrame], list[T]],
    ) -> dict[str, list[T]]:
        """Run ``fn`` for every camera (concurrently if configured) with fault isolation.

        One camera raising - a corrupt frame, a CUDA hiccup - yields no detections from that
        camera for the frame instead of killing the whole recording.  Only a camera that fails
        ``runtime.max_camera_failures`` frames *in a row* aborts the run.
        """

        def guarded(cid: str, frame: CameraFrame) -> list[T]:
            key = (stage, cid)
            try:
                out = fn(cid, frame)
            except Exception as exc:
                n = self._failures[key] = self._failures.get(key, 0) + 1
                logger.warning(
                    "%s/%s failed on frame %d (%d in a row): %r", stage, cid, frame.index, n, exc
                )
                if n >= self.cfg.runtime.max_camera_failures:
                    raise CameraFailureError(
                        f"{stage}/{cid} failed {n} consecutive frames; last error: {exc!r}"
                    ) from exc
                return []
            self._failures[key] = 0
            return out

        if self._pool is None:
            return {cid: guarded(cid, f) for cid, f in frames.items()}
        futures = {cid: self._pool.submit(guarded, cid, f) for cid, f in frames.items()}
        return {cid: fut.result() for cid, fut in futures.items()}

    # ------------------------------------------------------------------ one synchronised instant
    def process(self, synced: SyncedFrameSet) -> FrameResult:
        t, timer = synced.timestamp, self.timer

        # Stage 3: per-camera dual-stream detection (cameras run concurrently if workers > 1).
        def pose_and_embed(cid: str, frame: CameraFrame):
            dets = self.pose_trackers[cid].track(frame)
            if self.encoder is not None:
                for d in dets:
                    d.embedding = self.encoder.embed(frame.image, d.bbox_xyxy)
            return dets

        with timer.stage("3a_pose"):
            people = self._per_camera("pose", synced.frames, pose_and_embed)
        with timer.stage("3b_equipment"):
            equip2d = self._per_camera(
                "equipment", synced.frames, lambda cid, f: self.equipment_detectors[cid].detect(f)
            )

        # Stage 4: put every camera on the same instant, then associate / triangulate / filter.
        fuse_people, fuse_equip = people, equip2d
        if self.subframe is not None:
            with timer.stage("4_subframe"):
                fuse_people = {
                    cid: self.subframe.correct_people(synced.frames[cid], dets)
                    for cid, dets in people.items()
                }
                fuse_equip = {
                    cid: self.subframe.correct_equipment(synced.frames[cid], dets)
                    for cid, dets in equip2d.items()
                }
        with timer.stage("4a_fuse_players"):
            players = self.player_fuser.fuse(fuse_people, t)
        with timer.stage("4b_fuse_equipment"):
            equipment = self.equipment_tracker.update(self.equipment_fuser.fuse(fuse_equip), t)
        with timer.stage("4c_smooth"):
            for p in players:
                self.smoother.smooth(p, t)
            self.smoother.prune(t)

        # Stage 5: kinematics + player/equipment interactions.
        with timer.stage("5a_kinematics"):
            for p in players:
                self.kinematics.update(p, t)
            self.kinematics.prune(t)
        with timer.stage("5b_interactions"):
            events = self.interactions.update(players, equipment, synced.index, t)

        result = FrameResult(synced.index, t, players, equipment, events)
        with timer.stage("5c_export"):
            self.exporter.write(result)
        with timer.stage("5d_visualise"):
            self.viewer.log_frame(result)
            if self.overlay is not None:
                self.overlay.write(synced.frames, result, people)
        return result

    # ------------------------------------------------------------------ whole recording
    def run(
        self,
        max_frames: int | None = None,
        on_frame: Callable[[FrameResult], None] | None = None,
    ) -> RunSummary:
        start = time.perf_counter()
        n = 0
        players: set[int] = set()
        tracks: set[int] = set()
        events = 0
        reproj_sum, reproj_n = 0.0, 0
        try:
            for synced in self.source:
                if max_frames is not None and n >= max_frames:
                    break
                result = self.process(synced)
                n += 1
                players.update(p.global_id for p in result.players)
                tracks.update(e.track_id for e in result.equipment)
                events += len(result.events)
                for p in result.players:
                    e = p.reproj_error_px[np.isfinite(p.reproj_error_px)]
                    reproj_sum, reproj_n = reproj_sum + float(e.sum()), reproj_n + len(e)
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
            unique_player_ids=len(players),
            unique_equipment_tracks=len(tracks),
            events=events,
            mean_reproj_error_px=reproj_sum / reproj_n if reproj_n else float("nan"),
        )

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        for closer in (self.source.close, self.exporter.close, self.viewer.close,
                       self.overlay.close if self.overlay else lambda: None):  # fmt: skip
            closer()


# ---------------------------------------------------------------------------- factories


def build_pipeline_from_rig(
    cfg: Config, rig_path: str | Path, out_dir: str | Path
) -> TrackingPipeline:
    """Real recordings: synced video files + calibrated cameras + YOLO detectors."""
    from .detection import ColorHistogramEncoder, YoloEquipmentDetector, YoloPoseTracker
    from .ingest import SyncedVideoReader
    from .rig import load_rig

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rig = load_rig(rig_path)
    cameras = rig.load_cameras()
    source = SyncedVideoReader(rig.cameras, cfg.sync)
    for cid, size in source.frame_sizes.items():
        if tuple(size) != tuple(cameras[cid].image_size):
            source.close()
            raise ValueError(
                f"{cid}: video is {size[0]}x{size[1]} but its calibration is for "
                f"{cameras[cid].image_size[0]}x{cameras[cid].image_size[1]}; recalibrate or rescale"
            )
    return TrackingPipeline(
        cfg, cameras, source,
        {c: YoloPoseTracker(cfg.pose, c) for c in cameras},
        {c: YoloEquipmentDetector(cfg.equipment, c) for c in cameras},
        build_exporters(cfg.export, out, build_metadata(cfg, list(cameras), source.fps)),
        encoder=ColorHistogramEncoder(),
        viewer=make_viewer(cfg.export, out, cameras),
        overlay=OverlayWriter(out, cameras, source.fps) if cfg.export.overlays else None,
    )  # fmt: skip


def build_synthetic_pipeline(cfg: Config, scene, out_dir: str | Path) -> TrackingPipeline:
    """Ground-truth scene + fake detectors; exercises every stage except the neural networks."""
    from .synthetic import SyntheticEquipmentDetector, SyntheticFrameSource, SyntheticPoseTracker

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cams = scene.cameras
    return TrackingPipeline(
        cfg, cams, SyntheticFrameSource(scene),
        {c: SyntheticPoseTracker(scene, c) for c in cams},
        {c: SyntheticEquipmentDetector(scene, c) for c in cams},
        build_exporters(cfg.export, out, build_metadata(cfg, list(cams), scene.fps)),
        viewer=make_viewer(cfg.export, out, cams),
        overlay=OverlayWriter(out, cams, scene.fps) if cfg.export.overlays else None,
    )  # fmt: skip

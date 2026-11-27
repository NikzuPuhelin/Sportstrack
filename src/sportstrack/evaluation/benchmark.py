"""Run a tracking pipeline on the football scenario and score it against the exact ground truth."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config import Config
from ..export import MultiExporter
from ..football import (
    FootballEquipmentDetector,
    FootballFrameSource,
    FootballPoseTracker,
    FootballScene,
)
from ..pipeline import TrackingPipeline
from ..types import FrameResult
from .jitter import IdentityJitter, jitter_stats
from .mot import MotResult, evaluate_tracks
from .report import class_report

PERSON_THRESHOLD_M = (
    0.75  # a hypothesis within this distance of a player's hip centre is "that player"
)
BALL_THRESHOLD_M = 1.0
MAX_PERSON_SPEED = 12.0  # m/s: faster than any footballer, so a step this fast is a tracking jump
MAX_BALL_SPEED = 45.0


class _Collector:
    """Exporter that just keeps the results."""

    def __init__(self) -> None:
        self.results: list[FrameResult] = []

    def write(self, result: FrameResult) -> None:
        self.results.append(result)

    def close(self) -> None:
        pass


@dataclass
class BenchmarkRun:
    scene: FootballScene
    results: list[FrameResult]
    wall_s: float
    swaps: int  # identity swaps / resets made by the simulated local trackers
    stage_ms: dict[str, float] = field(default_factory=dict)


def run_football(
    scene: FootballScene,
    cfg: Config | None = None,
    *,
    render: bool = False,
    pipeline_factory: Callable[..., TrackingPipeline] | None = None,
    overlay=None,
    exporter=None,
    extra_exporters: Sequence = (),
) -> BenchmarkRun:
    """Process the whole scene with the pipeline (blank images unless ``render``).

    ``extra_exporters`` (e.g. a tracking-log writer) receive every frame as well as the scorer.
    """
    cfg = cfg or Config()
    cfg.export.overlays = False
    pose = {cid: FootballPoseTracker(scene, cid) for cid in scene.cameras}
    equip = {cid: FootballEquipmentDetector(scene, cid) for cid in scene.cameras}
    collector = _Collector()
    sink = exporter or (
        MultiExporter([collector, *extra_exporters]) if extra_exporters else collector
    )
    factory = pipeline_factory or TrackingPipeline
    pipe = factory(
        cfg, scene.cameras, FootballFrameSource(scene, render), pose, equip, sink, overlay=overlay
    )
    t0 = time.perf_counter()
    summary = pipe.run()
    wall = time.perf_counter() - t0
    results = collector.results
    return BenchmarkRun(
        scene, results, wall, sum(p.swaps for p in pose.values()), summary.stage_ms_mean
    )


def hypothesis_tables(
    results: list[FrameResult],
) -> tuple[list[dict[int, np.ndarray]], list[dict[int, np.ndarray]], list[dict[int, float]]]:
    people, balls, speeds = [], [], []
    for r in results:
        pl, sp = {}, {}
        for p in r.players:
            root = p.root
            if root is not None and np.isfinite(root).all():
                pl[p.global_id] = np.asarray(root, dtype=float)
                if np.isfinite(p.root_speed_mps):
                    sp[p.global_id] = float(p.root_speed_mps)
        people.append(pl)
        speeds.append(sp)
        balls.append(
            {
                e.track_id: np.asarray(e.position, dtype=float)
                for e in r.equipment
                if np.isfinite(e.position).all()
            }
        )
    return people, balls, speeds


def score_football(run: BenchmarkRun) -> dict[str, Any]:
    """Score a run: ``{"people": report, "ball": report, "summary": ...}`` (JSON-ready)."""
    scene = run.scene
    gt = scene.ground_truth()
    people_gt = [{**p, **o} for p, o in zip(gt["players"], gt["officials"], strict=True)]
    people_h, ball_h, speed_h = hypothesis_tables(run.results)
    n = min(len(run.results), scene.n_frames)
    people_gt, ball_gt = people_gt[:n], gt["ball"][:n]
    people_h, ball_h, speed_h = people_h[:n], ball_h[:n], speed_h[:n]

    res_p = evaluate_tracks(people_gt, people_h, threshold=PERSON_THRESHOLD_M, fps=scene.fps)
    jit_p = jitter_stats(
        res_p,
        fps=scene.fps,
        max_speed=MAX_PERSON_SPEED,
        speed_hyp=speed_h,
        speed_true=scene.true_speeds()[:n],
    )
    # the ball is judged in 3D, the people on the ground plane
    res_b = evaluate_tracks(ball_gt, ball_h, threshold=BALL_THRESHOLD_M, fps=scene.fps)
    jit_b = _ball_jitter(res_b, scene.fps)
    people = class_report("people", res_p, jit_p)
    ball = class_report("ball", res_b, jit_b)
    roles = {a: scene.role_of[a] for a in scene.actor_ids}
    for row in people["per_identity"]:
        row["role"] = roles.get(row["gt_id"])
    return {
        "people": people,
        "ball": ball,
        "summary": {
            "frames": n,
            "seconds": round(n / scene.fps, 2),
            "difficulty": scene.difficulty.__dict__
            if hasattr(scene.difficulty, "__dict__")
            else str(scene.difficulty),
            "wall_s": round(run.wall_s, 2),
            "fps": round(n / run.wall_s, 2) if run.wall_s else None,
            "local_tracker_id_swaps_or_resets": run.swaps,
            "stage_ms": {k: round(v, 2) for k, v in run.stage_ms.items()},
        },
    }


def _ball_jitter(res: MotResult, fps: float) -> dict[int, IdentityJitter]:
    return jitter_stats(res, fps=fps, max_speed=MAX_BALL_SPEED)


class MosaicVideoOverlay:
    """Pipeline overlay that writes annotated videos: every camera side by side (small, for the
    overview) and, optionally, one camera at full resolution (big enough to read every ID tag)."""

    def __init__(
        self,
        mosaic_path,
        cameras,
        *,
        fps: float,
        tile_width: int = 640,
        camera_path=None,
        camera_id: str | None = None,
    ):
        import cv2

        self._cv2 = cv2
        self.mosaic_path, self.cameras, self.fps, self.tile_width = (
            str(mosaic_path), dict(cameras), fps, tile_width,
        )  # fmt: skip
        self.camera_path = None if camera_path is None else str(camera_path)
        self.camera_id = camera_id if camera_id in self.cameras else next(iter(self.cameras))
        self._writers: dict[str, object] = {}

    def _write(self, path: str, img) -> None:
        if path not in self._writers:
            h, w = img.shape[:2]
            vw = self._cv2.VideoWriter(
                path, self._cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h)
            )
            if not vw.isOpened():
                raise RuntimeError(f"cannot write {path}: OpenCV has no usable mp4v encoder")
            self._writers[path] = vw
        self._writers[path].write(img)

    def write(self, frames, result: FrameResult, people_by_cam) -> None:
        from ..live.display import compose_mosaic, draw_hud
        from ..viz.overlay2d import render_overlay

        tiles = {}
        for cid, f in frames.items():
            full = self.camera_path is not None and cid == self.camera_id
            img = render_overlay(
                f.image, self.cameras[cid], result.players, result.equipment,
                people_by_cam.get(cid, ()), result.timestamp,
                out_width=None if full else self.tile_width,
            )  # fmt: skip
            if full:
                self._write(self.camera_path, img)
            tiles[cid] = img
        mosaic = compose_mosaic(tiles, tile_width=self.tile_width)
        draw_hud(
            mosaic,
            [
                f"t={result.timestamp:6.2f}s",
                f"players {len(result.players)}",
                f"balls {len(result.equipment)}",
            ],
        )
        self._write(self.mosaic_path, mosaic)

    def close(self) -> None:
        for w in self._writers.values():
            w.release()
        self._writers.clear()

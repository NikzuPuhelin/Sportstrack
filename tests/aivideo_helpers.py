"""Synthetic tracking logs and footage for the AI video tests: people with known skeletons, positions and jerseys."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sportstrack.aivideo.verify import Detection
from sportstrack.export import JsonlExporter
from sportstrack.types import Ball2D, CameraObservations2D, FrameResult2D, PersonDetection2D

# a standing person in COCO-17 order, x in body heights from the centre, y in body heights from the top of the head
STAND = np.array(
    [
        [0.0, 0.04], [0.02, 0.03], [-0.02, 0.03], [0.04, 0.04], [-0.04, 0.04],  # nose, eyes, ears
        [0.13, 0.20], [-0.13, 0.20], [0.17, 0.35], [-0.17, 0.35], [0.18, 0.50], [-0.18, 0.50],  # shoulders, elbows, wrists
        [0.08, 0.52], [-0.08, 0.52], [0.08, 0.74], [-0.08, 0.74], [0.08, 0.97], [-0.08, 0.97],  # hips, knees, ankles
    ]
)  # fmt: skip


@dataclass
class Spec:
    """One person: ``track_id`` is alive in frames ``f0..f1`` (inclusive) and walks ``cx0 + vx * frame``."""

    track_id: int
    f0: int
    f1: int
    cx0: float
    vx: float
    foot_y: float
    height: float
    colour: tuple[int, int, int] | None = None  # BGR torso colour painted into the footage


def skeleton(cx: float, foot_y: float, height: float) -> np.ndarray:
    return np.column_stack([cx + STAND[:, 0] * height, foot_y - height + STAND[:, 1] * height])


def spec_at(spec: Spec, frame: int) -> np.ndarray:
    return skeleton(spec.cx0 + spec.vx * frame, spec.foot_y, spec.height)


def write_2d_log(
    path: str | Path,
    specs: list[Spec],
    *,
    n: int = 60,
    fps: float = 30.0,
    size: tuple[int, int] = (640, 360),
    ball: dict[int, tuple[float, float]] | None = None,
    ball_observed: bool = True,
    drop_frames: set[int] | frozenset[int] = frozenset(),
) -> Path:
    path = Path(path)
    log = JsonlExporter(
        path,
        {"fps": fps, "cameras": ["cam1"], "config": {}},
        mode="2d",
        cameras={"cam1": {"image_size": list(size), "fps": fps}},
    )
    try:
        for f in range(n):
            if f in drop_frames:
                continue
            people = []
            for s in specs:
                if s.f0 <= f <= s.f1:
                    kp = spec_at(s, f)
                    conf = np.full(17, 0.9)
                    box = np.array(
                        [
                            kp[:, 0].min() - 3,
                            kp[:, 1].min() - 3,
                            kp[:, 0].max() + 3,
                            kp[:, 1].max() + 3,
                        ]
                    )
                    people.append(
                        PersonDetection2D("cam1", s.track_id, box, 0.9, np.column_stack([kp, conf]))
                    )
            balls = []
            if ball and f in ball:
                x, y = ball[f]
                balls.append(
                    Ball2D(
                        1,
                        np.array([x, y]),
                        np.array([x - 4, y - 4, x + 4, y + 4]),
                        0.8,
                        ball_observed,
                        np.zeros(2),
                        5,
                        True,
                    )
                )
            log.write(FrameResult2D(f, f / fps, {"cam1": CameraObservations2D(people, [], balls)}))
    finally:
        log.close()
    return path


def write_footage(
    path: str | Path,
    specs: list[Spec],
    *,
    n: int = 60,
    fps: float = 30.0,
    size: tuple[int, int] = (640, 360),
) -> Path:
    """A video of the same people: a grass background with each person's torso painted in their colour."""
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for f in range(n):
        img = np.full((h, w, 3), (52, 112, 58), np.uint8)
        for s in specs:
            if s.f0 <= f <= s.f1 and s.colour is not None:
                kp = spec_at(s, f)
                quad = kp[[5, 6, 12, 11]].astype(np.int32)
                cv2.fillConvexPoly(img, quad, s.colour)
        vw.write(img)
    vw.release()
    return Path(path)


def two_people(n: int = 60) -> list[Spec]:
    """Two people walking apart, large in a 640x360 picture."""
    return [
        Spec(1, 0, n - 1, 120.0, 2.0, 300.0, 180.0, (200, 200, 200)),
        Spec(2, 0, n - 1, 420.0, -1.5, 310.0, 170.0, (120, 60, 30)),
    ]


def skeleton_detector(clip_dir: str | Path, dx: float = 0.0, drop: int = 0, extra: int = 0):
    """A stand-in pose detector that 'sees' what the clip's ``skeletons.json`` says (frames are asked for in order)."""
    sk = json.loads((Path(clip_dir) / "skeletons.json").read_text())
    state = {"k": 0}

    def detect(img: np.ndarray) -> list[Detection]:
        frame = sk["frames"][state["k"]]
        state["k"] += 1
        out = []
        for p in frame["people"][drop:]:
            kp = np.array(
                [[np.nan, np.nan, 0.0] if j is None else [j[0] + dx, j[1], j[2]] for j in p["kp"]]
            )
            ok = np.isfinite(kp[:, 0])
            box = np.array([kp[ok, 0].min(), kp[ok, 1].min(), kp[ok, 0].max(), kp[ok, 1].max()])
            kp[~ok, :2] = 0.0
            out.append(Detection(kp, box, 0.9))
        for e in range(extra):  # people that are not in the tracking
            kp = skeleton(20.0 + 30 * e, 180.0, 60.0)
            out.append(
                Detection(
                    np.column_stack([kp, np.full(17, 0.9)]),
                    np.array([kp[:, 0].min(), kp[:, 1].min(), kp[:, 0].max(), kp[:, 1].max()]),
                    0.9,
                )
            )
        return out

    return detect

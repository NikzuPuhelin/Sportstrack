"""Virtual cameras for trying the live stack without any hardware (``sportstrack live --demo``).

A :class:`VirtualCamera` is a real-time :class:`~sportstrack.live.capture.FrameGrabber`: it paces
itself at the scene's frame rate and renders the synthetic scene (ground-grid background plus the
true stick figures and ball) as seen from one calibrated camera.  The matching
:class:`DemoPoseTracker` / :class:`DemoEquipmentDetector` then "detect" the people and the ball
with realistic pixel noise, so every stage - capture, synchronisation, fusion, filtering, overlay,
recording, logging - runs exactly as it would on real cameras.

The scene is played back and forth (ping-pong) so a demo can run indefinitely without jumps.
"""

from __future__ import annotations

import dataclasses
import time

import cv2
import numpy as np

from ..skeleton import COCO_EDGES
from ..synthetic import SyntheticEquipmentDetector, SyntheticPoseTracker, SyntheticScene
from ..types import CameraFrame, EquipmentDetection2D, PersonDetection2D


def pingpong(k: int, n: int) -> int:
    """Map an ever-increasing frame counter onto ``0..n-1..0..`` (no teleporting at the ends)."""
    if n <= 1:
        return 0
    period = 2 * (n - 1)
    m = k % period
    return m if m < n else period - m


class VirtualCamera:
    """``FrameGrabber`` that renders one camera's view of a synthetic scene in real time."""

    def __init__(self, scene: SyntheticScene, camera_id: str, fps: float | None = None):
        self.scene, self.camera_id = scene, camera_id
        self.fps = float(fps or scene.fps)
        self.size = scene.cameras[camera_id].image_size
        self._bg = scene.background(camera_id)
        self._k = 0
        self._epoch = 0.0

    def open(self) -> None:
        self._k = 0
        self._epoch = time.monotonic()

    def read(self) -> np.ndarray | None:
        due = self._epoch + self._k / self.fps
        delay = due - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        img = self.render(pingpong(self._k, self.scene.n_frames))
        self._k += 1
        return img

    def render(self, scene_frame: int) -> np.ndarray:
        sc, cam = self.scene, self.scene.cameras[self.camera_id]
        img = self._bg.copy()
        for pid in sc.player_ids:  # the "real" people: thick grey stick figures
            uv = cam.project(sc.player_pose(pid, scene_frame))
            ok = np.isfinite(uv).all(axis=1) & (np.abs(uv).max(axis=1) < 1e4)
            for a, b in COCO_EDGES:
                if ok[a] and ok[b]:
                    cv2.line(img, tuple(int(v) for v in uv[a]), tuple(int(v) for v in uv[b]),
                             (120, 120, 120), 5, cv2.LINE_AA)  # fmt: skip
            if ok[0]:
                cv2.circle(img, tuple(int(v) for v in uv[0]), 9, (140, 140, 140), -1, cv2.LINE_AA)
        ball = cam.project(sc.ball_position(scene_frame)[None])[0]
        if np.isfinite(ball).all() and np.abs(ball).max() < 1e4:
            cv2.circle(img, tuple(int(v) for v in ball), 6, (240, 240, 240), -1, cv2.LINE_AA)
        return img

    def close(self) -> None:
        pass


def _scene_frame(scene: SyntheticScene, frame: CameraFrame) -> CameraFrame:
    return dataclasses.replace(frame, index=pingpong(frame.source_index, scene.n_frames))


class DemoPoseTracker:
    """Synthetic pose "detector" driven by the camera's own frame counter."""

    def __init__(self, scene: SyntheticScene, camera_id: str):
        self.scene, self._inner = scene, SyntheticPoseTracker(scene, camera_id)

    def track(self, frame: CameraFrame) -> list[PersonDetection2D]:
        return self._inner.track(_scene_frame(self.scene, frame))


class DemoEquipmentDetector:
    def __init__(self, scene: SyntheticScene, camera_id: str):
        self.scene, self._inner = scene, SyntheticEquipmentDetector(scene, camera_id)

    def detect(self, frame: CameraFrame) -> list[EquipmentDetection2D]:
        return self._inner.detect(_scene_frame(self.scene, frame))


def make_demo_scene(n_players: int = 2, n_cameras: int = 4, fps: float = 30.0, seed: int = 0):
    """An 8-second loop of walking players and a bouncing ball (see :func:`pingpong`)."""
    return SyntheticScene(
        n_players=n_players,
        n_cameras=n_cameras,
        n_frames=int(8 * fps),
        fps=fps,
        keypoint_dropout=0.03,
        ball_miss_prob=0.1,
        seed=seed,
    )

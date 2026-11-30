"""Virtual cameras for trying the live stack without any hardware (``sportstrack live --demo``).

A :class:`VirtualCamera` is a real-time :class:`~sportstrack.live.capture.FrameGrabber`: it paces
itself at the scene's frame rate and renders the synthetic scene (ground-grid background plus the
true stick figures and ball) as seen from one calibrated camera.  The matching
:class:`DemoPoseTracker` / :class:`DemoEquipmentDetector` then "detect" the people and the ball
with realistic pixel noise, so every stage - capture, synchronisation, fusion, filtering, overlay,
recording, logging - runs exactly as it would on real cameras.

The walking scene is played back and forth (ping-pong) so a demo can run indefinitely without
jumps; the football play runs once and holds its last moment.

``football`` is the demanding demo: the scripted NFL-style play of :mod:`sportstrack.football` with
22 players and two officials in contact, a ball that is snapped, thrown, caught and lost in a pile,
and detector noise - the situation the tracker is built to survive.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
import time
import zipfile
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from ..football import FootballEquipmentDetector, FootballPoseTracker, FootballScene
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


def _scene_frame(scene: SyntheticScene | FootballScene, frame: CameraFrame) -> CameraFrame:
    return dataclasses.replace(frame, index=pingpong(frame.source_index, scene.n_frames))


def _held_frame(scene: FootballScene, frame: CameraFrame) -> CameraFrame:
    """The play runs once and then holds its last moment: played backwards, players and ball would
    reverse in an instant - no tracker should be asked to follow that."""
    return dataclasses.replace(frame, index=min(frame.source_index, scene.n_frames - 1))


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


# ----------------------------------------------------------------------------- football demo


def make_football_scene(
    n_cameras: int = 6, fps: float = 15.0, seed: int = 0, difficulty: str = "normal"
) -> FootballScene:
    """The scripted play at a rate a laptop can render and track in real time."""
    return FootballScene(
        seed=seed, fps=fps, duration_s=9.0, n_cameras=n_cameras, difficulty=difficulty
    )


_FOOTBALL_CACHE_VERSION = 2  # 2: an .npz of JPEG bytes (no pickle)


def _cache_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "sportstrack"


def prepare_football_frames(
    scene: FootballScene, progress: Callable[[str], None] | None = None
) -> dict[str, list[np.ndarray]]:
    """Render the whole play once, per camera, and keep each picture as a JPEG.

    Drawing 24 stick figures in Python, six cameras at a time, would eat the interpreter lock the
    tracker needs; decoding a JPEG releases it.  The pictures are kept on disk too, so only the
    first start of a given rig pays the few seconds this takes.
    """
    ids = list(scene.cameras)
    key = hashlib.sha1(  # a cache key, not a security measure
        repr(
            (_FOOTBALL_CACHE_VERSION, scene.seed, scene.fps, scene.n_frames, ids,
             [scene.cameras[c].image_size for c in ids], scene.difficulty)
        ).encode(),
        usedforsecurity=False,
    ).hexdigest()[:16]  # fmt: skip
    path = _cache_dir() / f"football_{key}.npz"
    cached = _load_jpegs(path, ids)
    if cached is not None:
        return cached
    if progress:
        progress(f"Rendering the football play for {len(ids)} cameras (first start only)...")
    frames: dict[str, list[np.ndarray]] = {}
    for cid in ids:
        frames[cid] = [
            cv2.imencode(".jpg", scene.render(cid, f), [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
            for f in range(scene.n_frames)
        ]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            _save_jpegs(fh, frames)
        tmp.replace(path)
    except OSError:
        pass  # a read-only home: just render every time
    return frames


def _save_jpegs(fh, frames: dict[str, list[np.ndarray]]) -> None:
    """Per camera, the JPEGs one after another and where each one ends: plain arrays, nothing to unpickle."""
    arrays: dict[str, np.ndarray] = {}
    for i, jpegs in enumerate(frames.values()):
        arrays[f"data_{i}"] = (
            np.concatenate([j.ravel() for j in jpegs]) if jpegs else np.zeros(0, np.uint8)
        )
        arrays[f"ends_{i}"] = np.cumsum([j.size for j in jpegs], dtype=np.int64)
    np.savez(fh, cameras=np.array(list(frames)), **arrays)


def _load_jpegs(path: Path, ids: list[str]) -> dict[str, list[np.ndarray]] | None:
    """What :func:`_save_jpegs` wrote, if it is there, readable and for these cameras."""
    try:
        with np.load(path, allow_pickle=False) as z:
            cameras = [str(c) for c in z["cameras"]]
            if set(cameras) != set(ids):
                return None
            return {
                cid: np.split(z[f"data_{i}"], z[f"ends_{i}"][:-1]) for i, cid in enumerate(cameras)
            }
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return None


class FootballVirtualCamera:
    """``FrameGrabber`` that plays one camera's view of the football play in real time."""

    def __init__(
        self,
        scene: FootballScene,
        camera_id: str,
        fps: float | None = None,
        frames: dict[str, list[np.ndarray]] | None = None,
    ):
        self.scene, self.camera_id = scene, camera_id
        self.fps = float(fps or scene.fps)
        self.size = scene.cameras[camera_id].image_size
        self._frames = frames
        self._k = 0
        self._epoch = 0.0

    def open(self) -> None:
        if self._frames is None:  # not prepared up front: do it now (slow, but correct)
            self._frames = prepare_football_frames(self.scene)
        self._k = 0
        self._epoch = time.monotonic()

    def read(self) -> np.ndarray | None:
        delay = self._epoch + self._k / self.fps - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        jpeg = self._frames[self.camera_id][min(self._k, self.scene.n_frames - 1)]
        self._k += 1
        return cv2.imdecode(jpeg, cv2.IMREAD_COLOR)

    def close(self) -> None:
        pass


class FootballDemoPoseTracker:
    """The simulated pose detector + per-camera tracker, driven by the camera's frame counter."""

    def __init__(self, scene: FootballScene, camera_id: str):
        self.scene, self._inner = scene, FootballPoseTracker(scene, camera_id)

    def track(self, frame: CameraFrame) -> list[PersonDetection2D]:
        return self._inner.track(_held_frame(self.scene, frame))


class FootballDemoEquipmentDetector:
    def __init__(self, scene: FootballScene, camera_id: str):
        self.scene, self._inner = scene, FootballEquipmentDetector(scene, camera_id)

    def detect(self, frame: CameraFrame) -> list[EquipmentDetection2D]:
        return self._inner.detect(_held_frame(self.scene, frame))

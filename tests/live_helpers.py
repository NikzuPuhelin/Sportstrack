"""Shared fakes for the live-capture tests."""

from __future__ import annotations

import time

import cv2
import numpy as np

from sportstrack.skeleton import NUM_KEYPOINTS
from sportstrack.types import CameraFrame, EquipmentDetection2D, PersonDetection2D


def make_clip(path, n=45, size=(320, 240), fps=30.0):
    """A tiny moving-square video standing in for a camera."""
    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(n):
        img = np.full((h, w, 3), 40, np.uint8)
        cv2.rectangle(img, (10 + 4 * i % 200, 60), (50 + 4 * i % 200, 140), (200, 200, 200), -1)
        vw.write(img)
    vw.release()
    return path


class FakeGrabber:
    """Frame source with scripted failures; paced like a real camera."""

    def __init__(self, fps=60.0, size=(64, 48), fail_open=0, fail_reads=0, fill=None):
        self.fps, self.size = fps, size
        self._fail_open, self._fail_reads = fail_open, fail_reads
        self.opened = self.closed = 0
        self.n = 0
        self._fill = fill

    def open(self):
        if self._fail_open > 0:
            self._fail_open -= 1
            raise RuntimeError("device busy")
        self.opened += 1

    def read(self):
        time.sleep(1.0 / self.fps)
        if self._fail_reads > 0:
            self._fail_reads -= 1
            return None
        self.n += 1
        value = self.n % 250 if self._fill is None else self._fill
        return np.full((self.size[1], self.size[0], 3), value, np.uint8)

    def close(self):
        self.closed += 1


class FakePose:
    """One walking 'person' per camera with a plausible skeleton."""

    def __init__(self, camera_id):
        self.camera_id = camera_id

    def track(self, frame: CameraFrame):
        h, w = frame.image.shape[:2]
        cx, cy = w * (0.3 + 0.002 * (frame.source_index % 100)), h * 0.5
        kp = np.zeros((NUM_KEYPOINTS, 3))
        kp[:, 0] = cx + np.linspace(-8, 8, NUM_KEYPOINTS)
        kp[:, 1] = cy + np.linspace(-40, 40, NUM_KEYPOINTS)
        kp[:, 2] = 0.9
        bbox = np.array([cx - 20, cy - 45, cx + 20, cy + 45])
        return [PersonDetection2D(self.camera_id, 7, bbox, 0.9, kp)]


class FakeEquipment:
    def __init__(self, camera_id):
        self.camera_id = camera_id

    def detect(self, frame: CameraFrame):
        return [
            EquipmentDetection2D(self.camera_id, "sports ball", np.array([5.0, 5, 15, 15]), 0.8)
        ]


def patch_detectors(monkeypatch):
    """Replace the YOLO wrappers (need weights + torch) with the fakes above."""
    from sportstrack.live.session import LiveSession

    monkeypatch.setattr(
        LiveSession,
        "_real_detectors",
        lambda self, ids: (
            {c: FakePose(c) for c in ids},
            {c: FakeEquipment(c) for c in ids},
        ),
    )

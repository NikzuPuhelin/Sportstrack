"""Shared fakes for the live-capture tests."""

from __future__ import annotations

import time

import cv2
import numpy as np

from sportstrack.config import Config
from sportstrack.export import JsonlExporter, build_metadata
from sportstrack.live import OverlayRecorder
from sportstrack.skeleton import NUM_KEYPOINTS
from sportstrack.types import (
    CameraFrame,
    CameraObservations2D,
    EquipmentDetection2D,
    FrameResult2D,
    PersonDetection2D,
)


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


class FakeCameras:
    """A set of cameras that can be plugged in and out: stands in for ``CvGrabber``.

    ``cams.plug("rtsp://a/x")`` makes that target deliver frames, ``cams.unplug(...)`` makes it
    fail to open / return nothing - exactly what a real device or stream does."""

    def __init__(self, fps: float = 60.0, size=(96, 72), plugged_fn=None):
        self.plugged: set[str] = set()
        self.plugged_fn = plugged_fn  # () -> set of targets that are plugged in right now
        self.fps, self.size = fps, size
        self.opened: list[str] = []

    def is_plugged(self, target: str) -> bool:
        return target in (self.plugged_fn() if self.plugged_fn else self.plugged)

    def plug(self, *targets: str) -> None:
        self.plugged.update(targets)

    def unplug(self, *targets: str) -> None:
        self.plugged.difference_update(targets)

    def install(self, monkeypatch) -> None:
        cams = self

        class Grabber:
            def __init__(self, spec, settings):
                self.spec = spec
                self.fps, self.size = cams.fps, cams.size
                self.n = 0

            def open(self):
                from sportstrack.live import CaptureOpenError

                if not cams.is_plugged(str(self.spec.target)):
                    raise CaptureOpenError(f"cannot open {self.spec.target}")
                cams.opened.append(str(self.spec.target))

            def read(self):
                time.sleep(1.0 / cams.fps)
                if not cams.is_plugged(str(self.spec.target)):
                    return None
                self.n += 1
                return np.full((cams.size[1], cams.size[0], 3), 40 + self.n % 200, np.uint8)

            def close(self):
                pass

        monkeypatch.setattr("sportstrack.live.session.CvGrabber", Grabber)


def wait_until(condition, timeout: float = 8.0, step: float = 0.02) -> bool:
    """Poll ``condition`` until it is true (returns True) or ``timeout`` passes (False)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(step)
    return bool(condition())


def write_rolled_session(folder, fps: float = 10.0):
    """A finished 2D session (2 cameras, one frame every half second for six seconds) whose
    overlay video came in three files, like a real one when sources connect while recording:

    * ``overlay_001`` (64x48, grey 60) from 0 s: one camera;
    * ``overlay_002`` (128x48, grey 200) from 2 s: a second camera connected and stayed;
    * recording was switched off from about 3.6 s to 5 s, then ``overlay_003`` (128x48, grey 120).
    """
    from pathlib import Path

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    marks = []

    def img(w, v):
        return np.full((48, w, 3), v, np.uint8)

    rec = OverlayRecorder(
        folder,
        fps,
        on_segment=lambda path, t, f: marks.append(
            {"kind": "overlay", "file": path.name, "start_s": t, "fps": f}
        ),
    )
    rec.start()
    for t in (0.0, 0.5):
        rec.write(img(64, 60), t)
    for t in (1.0, 1.5):
        rec.write(img(128, 200), t)  # still written to the first file until the size has held
    for t in (2.0, 2.5, 3.0, 3.5):
        rec.write(img(128, 200), t)  # ... for a second: the second file begins at 2.0 s
    rec.stop()
    rec.start()
    for t in (5.0, 5.5, 6.0):
        rec.write(img(128, 120), t)
    rec.close()

    log = JsonlExporter(
        folder / "tracking.jsonl",
        build_metadata(Config(), ["c1", "c2"], fps),
        mode="2d",
        cameras={"c1": {"device": "d1"}, "c2": {"device": "d2"}},
    )
    for m in marks:
        log.write_marker(m)
    for i in range(13):
        log.write(
            FrameResult2D(
                i, i * 0.5, {"c1": CameraObservations2D([], []), "c2": CameraObservations2D([], [])}
            )
        )
    log.close()
    return marks

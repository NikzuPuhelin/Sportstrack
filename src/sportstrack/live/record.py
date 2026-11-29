"""Recording of a live session: the annotated view and (optionally) the raw camera streams.

* :class:`OverlayRecorder` - what you see on screen (all cameras tiled, tracking drawn on top) as
  one MP4.  Written at a *constant* frame rate from the real capture timestamps, so a tracker that
  only manages 12 fps still produces a video whose duration equals wall-clock time.
* :class:`RawRecorder` - one untouched video per camera plus a ``.timestamps.txt`` sidecar with the
  exact arrival time of every frame, for re-processing offline.  Encoding runs on its own thread
  with a bounded queue so a slow disk can never stall capture or tracking.

Both can be switched on and off while the session is running (window key ``r`` / the web page's
button); every "on" starts a new numbered file.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Mapping
from pathlib import Path

import cv2
import numpy as np

from .capture import Snapshot

logger = logging.getLogger(__name__)


class RecorderError(RuntimeError):
    pass


def _open_writer(path: Path, fourcc: str, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc[:4].ljust(4)), fps, size)
    if not vw.isOpened():
        raise RecorderError(
            f"cannot write {path}: OpenCV has no usable {fourcc!r} encoder "
            "(try --codec MJPG with an .avi container)"
        )
    return vw


def _extension(fourcc: str) -> str:
    return ".avi" if fourcc.upper() in ("MJPG", "XVID", "DIVX", "I420") else ".mp4"


class CfrVideoWriter:
    """Constant-frame-rate writer: frames are dropped or repeated to follow the timestamps."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int], fourcc: str = "mp4v"):
        if fps <= 0:
            raise ValueError("fps must be > 0")
        self.path, self.fps, self.size = path, float(fps), size
        self._vw = _open_writer(path, fourcc, self.fps, size)
        self._t0: float | None = None
        self._last: np.ndarray | None = None
        self.frames_written = 0

    def write(self, frame: np.ndarray, timestamp: float) -> int:
        """Write ``frame`` for time ``timestamp``; returns how many video frames that produced."""
        if self._t0 is None:
            self._t0 = timestamp
        # Each input frame belongs to the *nearest* output slot (robust to timestamp jitter and
        # to frames that land exactly on the grid); empty slots repeat it, taken slots drop it.
        due = round((timestamp - self._t0) * self.fps) + 1 - self.frames_written
        if due <= 0:
            return 0  # tracker is faster than the video rate: skip
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        for _ in range(min(due, int(self.fps * 5) + 1)):  # cap repeats after a long stall
            self._vw.write(frame)
        self.frames_written += due
        self._last = frame
        return due

    def pad_until(self, timestamp: float) -> int:
        """Hold the last picture up to ``timestamp``.  Used when the recording goes on in another
        file, so that the files together cover the timeline without a gap; returns the number of
        video frames this added."""
        if self._t0 is None or self._last is None:
            return 0
        due = round((timestamp - self._t0) * self.fps) - self.frames_written
        if due <= 0:
            return 0
        for _ in range(min(due, int(self.fps * 5) + 1)):
            self._vw.write(self._last)
        self.frames_written += due
        return due

    def release(self) -> None:
        self._vw.release()


class MemoryBudget:
    """A shared limit on the memory that recorders may hold in their queues, so that the number
    of cameras (each with a queue of frames waiting for the disk) can never exhaust the machine:
    a frame that does not fit is dropped from the *recording* - capture and tracking never wait."""

    def __init__(self, limit_bytes: int):
        self.limit = int(limit_bytes)
        self._used = 0
        self._lock = threading.Lock()

    def acquire(self, n: int) -> bool:
        with self._lock:
            if self._used + n > self.limit:
                return False
            self._used += n
            return True

    def release(self, n: int) -> None:
        with self._lock:
            self._used = max(0, self._used - n)

    @property
    def used(self) -> int:
        return self._used


class OverlayRecorder:
    """Toggleable recorder of the annotated mosaic.

    The picture changes size when cameras connect or disconnect.  A video file has one size, so
    when the picture has stayed at a new size for ``rollover_after_s`` the recording continues in
    a new numbered file (a flapping camera in between does not cut the video into pieces)."""

    def __init__(
        self,
        out_dir: str | Path,
        fps: float,
        fourcc: str = "mp4v",
        stem: str = "overlay",
        on_segment: Callable[[Path, float, float], None] | None = None,
        rollover_after_s: float = 1.0,
    ):
        self.out_dir = Path(out_dir)
        self.rollover_after_s = float(rollover_after_s)
        self._pending: tuple[tuple[int, int], float] | None = None  # (size, since)
        self.fps, self.fourcc, self.stem = float(fps), fourcc, stem
        # Called with (path, start_timestamp, fps) when a take's file is created, so the take can
        # be located on the session timeline (the tracking log stores it as a marker).
        self.on_segment = on_segment
        self._writer: CfrVideoWriter | None = None
        self._segment = 0
        self._lock = threading.Lock()
        self.recording = False
        self.paths: list[Path] = []

    def start(self) -> None:
        with self._lock:
            self.recording = True  # the file is created on the first frame (size is known then)

    def stop(self) -> None:
        with self._lock:
            self.recording = False
            self._close_writer()

    def _close_writer(self) -> None:  # caller holds the lock
        self._pending = None
        if self._writer is not None:
            self._writer.release()
            logger.info("overlay recording saved: %s", self._writer.path)
            self._writer = None

    def write(self, image: np.ndarray, timestamp: float) -> None:
        with self._lock:
            if not self.recording:
                return
            size = (image.shape[1], image.shape[0])
            if self._writer is not None and size != self._writer.size:
                if self._pending is None or self._pending[0] != size:
                    self._pending = (size, timestamp)
                elif timestamp - self._pending[1] >= self.rollover_after_s:
                    # a new size to stay: continue in a new file, which begins where this one
                    # ends (the last picture is held until then), so that Replay finds a picture
                    # for every moment of the recording
                    self._writer.pad_until(timestamp)
                    self._close_writer()
            else:
                self._pending = None
            if self._writer is None:
                self._segment += 1
                path = self.out_dir / f"{self.stem}_{self._segment:03d}{_extension(self.fourcc)}"
                h, w = image.shape[:2]
                self._writer = CfrVideoWriter(path, self.fps, (w, h), self.fourcc)
                self.paths.append(path)
                logger.info("overlay recording started: %s", path)
                if self.on_segment is not None:
                    try:
                        self.on_segment(path, timestamp, self.fps)
                    except Exception:
                        logger.exception("recording marker callback failed")
            self._writer.write(image, timestamp)

    def close(self) -> None:
        self.stop()


class RawRecorder:
    """Records one camera's raw frames (+ timestamps) on a background thread."""

    def __init__(
        self,
        camera_id: str,
        out_dir: str | Path,
        fps: float,
        fourcc: str = "MJPG",
        queue_frames: int = 30,
        budget: MemoryBudget | None = None,
    ):
        self.camera_id = camera_id
        self.budget = budget
        self.out_dir = Path(out_dir)
        self.fps = float(fps) if fps and fps > 0 else 30.0
        self.fourcc = fourcc
        self._q: queue.Queue[tuple[np.ndarray, float] | None] = queue.Queue(maxsize=queue_frames)
        self._thread: threading.Thread | None = None
        self._segment = 0
        self.recording = False
        self.dropped = 0
        self.frames_written = 0
        self.paths: list[Path] = []
        self._origin = 0.0

    def start(self, origin: float = 0.0, fps: float | None = None) -> None:
        """Begin a new file.  ``origin`` is subtracted from timestamps in the sidecar file;
        ``fps`` (the camera's measured rate) overrides the nominal rate for the video header."""
        if self.recording:
            return
        if fps and fps > 0:
            self.fps = float(fps)
        self._origin = origin
        self._segment += 1
        stem = f"raw_{self.camera_id}_{self._segment:03d}"
        video = self.out_dir / f"{stem}{_extension(self.fourcc)}"
        self.paths.append(video)
        self._q = queue.Queue(maxsize=self._q.maxsize)
        self._thread = threading.Thread(
            target=self._run, args=(video, self.out_dir / f"{stem}.timestamps.txt", self._q),
            name=f"raw-{self.camera_id}", daemon=True,
        )  # fmt: skip
        self.recording = True
        self._thread.start()

    def stop(self) -> None:
        if not self.recording:
            return
        self.recording = False
        self._q.put(None)  # sentinel: flush and close
        if self._thread is not None:
            self._thread.join(timeout=30)
            self._thread = None

    def on_frame(self, camera_id: str, snap: Snapshot) -> None:
        """``CameraStream`` listener: queue the frame, never block the capture thread."""
        if not self.recording:
            return
        nbytes = int(snap.image.nbytes)
        if self.budget is not None and not self.budget.acquire(nbytes):
            self.dropped += 1  # too many frames are waiting for the disk, over all cameras
            return
        try:
            self._q.put_nowait((snap.image, snap.timestamp))
        except queue.Full:
            self.dropped += 1
            if self.budget is not None:
                self.budget.release(nbytes)

    def _run(self, video: Path, stamps: Path, q: queue.Queue) -> None:
        writer: cv2.VideoWriter | None = None
        ts_fh = None
        n = 0
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                image, ts = item
                nbytes = int(image.nbytes)
                if writer is None:  # files are created with the first frame, never empty
                    h, w = image.shape[:2]
                    writer = _open_writer(video, self.fourcc, self.fps, (w, h))
                    ts_fh = open(stamps, "w", encoding="utf-8")  # noqa: SIM115 - closed below
                    ts_fh.write(f"# camera: {self.camera_id}\n# columns: frame_index timestamp_s\n")
                writer.write(image)
                ts_fh.write(f"{n} {ts - self._origin:.6f}\n")
                n += 1
                if self.budget is not None:
                    self.budget.release(nbytes)
        except Exception:
            logger.exception("%s: raw recording failed", self.camera_id)
        finally:
            if self.budget is not None:  # whatever never reached the disk gives its memory back
                while True:
                    try:
                        left = q.get_nowait()
                    except queue.Empty:
                        break
                    if left is not None:
                        self.budget.release(int(left[0].nbytes))
            if writer is not None:
                writer.release()
            if ts_fh is not None:
                ts_fh.close()
            self.frames_written += n
            if n:
                logger.info("%s: raw recording saved: %s (%d frames)", self.camera_id, video, n)
            if self.dropped:
                logger.warning(
                    "%s: raw recording dropped %d frames (disk too slow for this resolution)",
                    self.camera_id,
                    self.dropped,
                )


class RecordingController:
    """One switch for everything that records (overlay video + raw streams).

    Raw recorders can join and leave while it runs (a camera that connects during a recording is
    recorded from that moment; one that disconnects keeps the take it has so far)."""

    def __init__(
        self,
        overlay: OverlayRecorder | None = None,
        raw: Mapping[str, RawRecorder] | None = None,
        origin: float = 0.0,
        fps_of: Callable[[str], float] | None = None,
    ):
        self.overlay = overlay
        self._lock = threading.RLock()
        self._raw: dict[str, RawRecorder] = dict(raw or {})
        self._retired: list[RawRecorder] = []
        self.origin = origin
        self._fps_of = fps_of
        self._on = False

    @property
    def raw(self) -> dict[str, RawRecorder]:
        with self._lock:
            return dict(self._raw)

    @property
    def available(self) -> bool:
        return self.overlay is not None or bool(self.raw)

    @property
    def recording(self) -> bool:
        return bool(
            (self.overlay and self.overlay.recording) or any(r.recording for r in self.raw.values())
        )

    def set_recording(self, on: bool) -> bool:
        with self._lock:
            self._on = on
            raw = dict(self._raw)
        if on:
            if self.overlay:
                self.overlay.start()
            for cid, r in raw.items():
                r.start(self.origin, self._fps_of(cid) if self._fps_of else None)
        else:
            if self.overlay:
                self.overlay.stop()
            for r in raw.values():
                r.stop()
        return self.recording

    def add_raw(self, camera_id: str, recorder: RawRecorder) -> None:
        """Take a camera's raw recorder in; it starts at once if a recording is under way."""
        with self._lock:
            self._raw[camera_id] = recorder
            on = self._on
        if on:
            recorder.start(self.origin, self._fps_of(camera_id) if self._fps_of else None)

    def remove_raw(self, camera_id: str) -> None:
        """A camera went away: finish its take (its files stay in :meth:`files`)."""
        with self._lock:
            rec = self._raw.pop(camera_id, None)
            if rec is not None:
                self._retired.append(rec)
        if rec is not None:
            rec.stop()

    def toggle(self) -> bool:
        return self.set_recording(not self.recording)

    def files(self) -> list[str]:
        """Recordings that actually exist on disk (a take with no frames leaves no file)."""
        with self._lock:
            recorders = [*self._raw.values(), *self._retired]
        paths = list(self.overlay.paths) if self.overlay else []
        for r in recorders:
            paths.extend(r.paths)
        return [str(p) for p in paths if p.exists()]

    def close(self) -> None:
        self.set_recording(False)

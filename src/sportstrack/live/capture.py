"""Live frame capture: one background thread per camera feeding a small ring buffer.

Each :class:`CameraStream` grabs frames as fast as the device delivers them and stamps every
frame with the monotonic clock the moment it arrives.  Consumers never block the camera: they ask
for the *latest* frame or the frame *nearest to a time*, so a slow tracker simply skips frames
instead of building up latency.  A dead camera (unplugged USB cable, stalled stream) is
re-opened automatically with back-off while the rest of the rig keeps running.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from .. import system
from ..video import fourcc as fourcc_code
from .devices import SourceSpec, capture_target


def device_backend() -> int:
    """OpenCV's capture backend for a local camera here: V4L2 on Linux, DirectShow on Windows (the order
    :func:`~sportstrack.live.devices.list_capture_devices` lists cameras in), AVFoundation on macOS."""
    if system.IS_WINDOWS:
        return cv2.CAP_DSHOW
    if system.IS_MACOS:
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_V4L2


logger = logging.getLogger(__name__)

Listener = Callable[[str, "Snapshot"], None]


@dataclass(frozen=True)
class Snapshot:
    """One captured frame.  Treat ``image`` as read-only: it is shared with every consumer."""

    index: int  # per-camera counter over *all* captured frames, starting at 0
    timestamp: float  # monotonic-clock seconds at which the frame arrived (latency-corrected)
    image: np.ndarray  # BGR, HxWx3


@dataclass
class CaptureSettings:
    """Requested capture mode.  Zero / empty means "leave the device default"."""

    width: int = 1280
    height: int = 720
    fps: float = 30.0
    fourcc: str = "MJPG"  # MJPG keeps several USB cameras within one bus's bandwidth
    buffer_frames: int = 8  # ring-buffer depth per camera
    reconnect_delay_s: float = 1.0
    max_read_failures: int = 5  # consecutive failed reads before the device is re-opened
    loop_files: bool = False  # restart file sources at EOF (testing without cameras)
    realtime_files: bool = True  # pace file sources at their native fps
    # Every frame of a file is delivered: it is read as fast as the consumer takes frames (never ahead of
    # it, never dropping one), stamped with the video's own time and not looped; at the end of the file
    # the stream is *finished*.  Meant for file sources tracked for their data, not as a stand-in camera.
    lossless: bool = False
    open_timeout_s: float = 8.0  # network streams: a host that does not answer must not hang us

    @classmethod
    def as_delivered(cls) -> CaptureSettings:
        """No requested size, rate or codec: the source as it comes (for a probe or a still picture)."""
        return cls(width=0, height=0, fps=0, fourcc="")


class FrameGrabber(Protocol):
    """Blocking frame source.  Implementations: :class:`CvGrabber`, the demo's virtual camera."""

    fps: float  # nominal frame rate (0 if unknown)
    size: tuple[int, int]  # (width, height) once opened

    def open(self) -> None: ...

    def read(self) -> np.ndarray | None:
        """Next frame, or ``None`` if the read failed / the stream ended."""

    def close(self) -> None: ...


class CaptureOpenError(RuntimeError):
    pass


# Opening a network stream makes FFmpeg read ahead to learn about it, and the first reads hand that
# backlog over in one burst (about a second of video in a few milliseconds).  Those frames are old,
# and stamped on arrival they would all get "now", which also ruins the measured frame rate - so
# for a moment after opening, frames served from the buffer are dropped: a read that returns in well
# under a frame period did not have to wait for the network.
BACKLOG_WINDOW_S = 2.0
BACKLOG_FRACTION = 0.6  # of the frame period (when the stream says its rate) ...
BACKLOG_READ_S = 0.008  # ... else this many seconds
# Reads in a row that had to wait before the stream counts as live (one slow read can be a busy CPU).
BACKLOG_LIVE_READS = 3


class CvGrabber:
    """OpenCV capture for a local camera (V4L2, DirectShow), a video file or a network stream."""

    def __init__(self, spec: SourceSpec, settings: CaptureSettings | None = None):
        self.spec = spec
        self.settings = settings or CaptureSettings()
        self.fps = 0.0
        self.size = (0, 0)
        self._cap: cv2.VideoCapture | None = None
        self._next_due = 0.0
        self._drain_until = 0.0
        self._served_fast_s = BACKLOG_READ_S
        self._waited = 0

    def open(self) -> None:
        s = self.settings
        backend = device_backend() if self.spec.device else cv2.CAP_ANY
        cap = self._open(backend)
        if not cap.isOpened():
            cap.release()
            hint = (
                " (in use by another program? Or camera access is off: Settings > Privacy & security > Camera,"
                " 'Let desktop apps access your camera')"
                if self.spec.device and system.IS_WINDOWS
                else ""
            )
            raise CaptureOpenError(f"cannot open {self.spec.label}{hint}")
        if self.spec.device:
            # The FOURCC must be set before the size, or many UVC drivers fall back to YUYV
            # (uncompressed), which caps the frame rate and saturates the USB bus.
            if s.fourcc:
                cap.set(cv2.CAP_PROP_FOURCC, fourcc_code(s.fourcc))
            if s.width and s.height:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, s.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, s.height)
            if s.fps:
                cap.set(cv2.CAP_PROP_FPS, s.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # drivers may ignore it; lower latency if not
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.size = (
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self._cap = cap
        self._next_due = time.monotonic()
        is_stream = isinstance(self.spec.target, str) and "://" in self.spec.target
        self._drain_until = time.monotonic() + BACKLOG_WINDOW_S if is_stream else 0.0
        self._served_fast_s = (
            BACKLOG_FRACTION / self.fps if 5.0 <= self.fps <= 120.0 else BACKLOG_READ_S
        )
        self._waited = 0

    def _open(self, backend: int) -> cv2.VideoCapture:
        target = capture_target(self.spec)
        is_url = isinstance(target, str) and "://" in target
        if is_url and str(target).startswith(("rtsp://", "rtsps://")):
            # UDP loses packets and is often blocked; TCP is what cameras are used with
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        if is_url and self.settings.open_timeout_s > 0:
            ms = int(self.settings.open_timeout_s * 1000)
            try:
                return cv2.VideoCapture(
                    target,
                    backend,
                    [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, ms],
                )
            except (TypeError, cv2.error):  # an OpenCV without the parameter list
                pass
        return cv2.VideoCapture(target, backend)

    def read(self) -> np.ndarray | None:
        cap = self._cap
        if cap is None:
            return None
        paced = not self.spec.device and self.settings.realtime_files and self.fps > 0
        if paced and str(self.spec.target).split("://")[0] in ("rtsp", "http", "https", "rtmp"):
            paced = False  # network streams are paced by the sender
        if paced:
            delay = self._next_due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._next_due = max(self._next_due, time.monotonic() - 0.1) + 1.0 / self.fps
        while True:
            started = time.monotonic()
            ok, frame = cap.read()
            if self._drain_until and ok:
                now = time.monotonic()
                if now < self._drain_until:
                    if now - started < self._served_fast_s:
                        self._waited = 0
                        continue  # from the buffer FFmpeg filled while opening the stream: old, dropped
                    self._waited += 1
                    if self._waited < BACKLOG_LIVE_READS:
                        continue  # it waited for the network - or the CPU was busy: not sure yet
                self._drain_until = 0.0  # frames arrive in real time: the backlog is gone
            break
        if not ok and self.settings.loop_files and not self.spec.device:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        return frame if ok and frame is not None else None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class CameraStream:
    """Background capture of one camera into a ring buffer, with auto-reconnect."""

    ONLINE, OFFLINE, STARTING, STOPPED = "online", "offline", "starting", "stopped"
    ENDED = "ended"  # a lossless file that has been read to its end

    def __init__(
        self,
        camera_id: str,
        grabber_factory: Callable[[], FrameGrabber],
        settings: CaptureSettings | None = None,
        *,
        latency_s: float = 0.0,
        cond: threading.Condition | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.camera_id = camera_id
        self.settings = settings or CaptureSettings()
        self.latency_s = float(latency_s)
        self._factory = grabber_factory
        self._clock = clock
        self._cond = cond or threading.Condition()
        self._buffer: deque[Snapshot] = deque(maxlen=max(2, self.settings.buffer_frames))
        self._lock = threading.Lock()
        self._listeners: list[Listener] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._count = 0
        self._interval_ema: float | None = None
        self._nominal_fps = 0.0
        self.status = self.STARTING
        self.last_error: str | None = None
        self.reconnects = 0
        self.size = (0, 0)
        self._consumed = -1  # lossless: the last frame the consumer has taken
        self._origin: float | None = None  # lossless: the video's time zero on the clock
        self.ended = False

    # ------------------------------------------------------------------ lossless files
    @property
    def lossless(self) -> bool:
        """Whether every frame of this (file) source is delivered, see :class:`CaptureSettings`."""
        return self.settings.lossless

    @property
    def pending(self) -> int:
        """Lossless: frames read that the consumer has not taken yet."""
        return self._count - (self._consumed + 1)

    @property
    def finished(self) -> bool:
        """A lossless file that has been read to its end and whose frames have all been taken."""
        return self.ended and self.pending <= 0

    def next_unconsumed(self) -> Snapshot | None:
        """Lossless: the oldest frame the consumer has not taken yet (it has to :meth:`consume` it)."""
        with self._lock:
            want = self._consumed + 1
            for snap in self._buffer:
                if snap.index >= want:
                    return snap
            return None

    def consume(self, index: int) -> None:
        """Lossless: the consumer took frames up to ``index``; the reader may go on."""
        with self._lock:
            self._consumed = max(self._consumed, index)
        with self._cond:
            self._cond.notify_all()

    # ------------------------------------------------------------------ consumer side
    def add_listener(self, fn: Listener) -> None:
        """Call ``fn(camera_id, snapshot)`` from the capture thread for every captured frame."""
        self._listeners.append(fn)

    def latest(self) -> Snapshot | None:
        with self._lock:
            return self._buffer[-1] if self._buffer else None

    def nearest(self, t: float) -> Snapshot | None:
        """Buffered frame whose timestamp is closest to ``t`` (monotonic seconds)."""
        with self._lock:
            if not self._buffer:
                return None
            return min(self._buffer, key=lambda s: abs(s.timestamp - t))

    @property
    def frames_captured(self) -> int:
        return self._count

    @property
    def fps(self) -> float:
        """Measured frame rate (falls back to the device's nominal rate before it is known)."""
        if self._interval_ema and self._interval_ema > 0:
            return 1.0 / self._interval_ema
        return self._nominal_fps

    # ------------------------------------------------------------------ producer side
    def push(self, image: np.ndarray, timestamp: float | None = None) -> Snapshot:
        """Insert a frame (used by the capture thread, and directly by tests / virtual cameras)."""
        ts = (self._clock() if timestamp is None else timestamp) - self.latency_s
        with self._lock:
            prev = self._buffer[-1] if self._buffer else None
            snap = Snapshot(self._count, ts, image)
            self._count += 1
            self._buffer.append(snap)
            if prev is not None and ts > prev.timestamp:
                dt = ts - prev.timestamp
                self._interval_ema = (
                    dt if self._interval_ema is None else 0.9 * self._interval_ema + 0.1 * dt
                )
        self.status = self.ONLINE
        for fn in self._listeners:
            try:
                fn(self.camera_id, snap)
            except Exception:  # a broken recorder must not stop the camera
                logger.exception("%s: frame listener failed", self.camera_id)
        with self._cond:
            self._cond.notify_all()
        return snap

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name=f"capture-{self.camera_id}", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                logger.warning(
                    "%s: capture thread did not stop within %.1fs", self.camera_id, timeout
                )
        self.status = self.STOPPED

    def _run(self) -> None:
        s = self.settings
        grabber: FrameGrabber | None = None
        failures = 0
        while not self._stop.is_set():
            if grabber is None:
                try:
                    grabber = self._factory()
                    grabber.open()
                    self._nominal_fps = float(getattr(grabber, "fps", 0.0) or 0.0)
                    self.size = tuple(getattr(grabber, "size", (0, 0)))
                    failures = 0
                    self.last_error = None
                    logger.info(
                        "%s: opened (%dx%d @ %.1f fps)",
                        self.camera_id, self.size[0], self.size[1], self._nominal_fps,
                    )  # fmt: skip
                except Exception as exc:
                    self._fail(f"open failed: {exc}")
                    if grabber is not None:
                        self._safe_close(grabber)
                    grabber = None
                    self._stop.wait(s.reconnect_delay_s)
                    continue
            try:
                frame = grabber.read()
            except Exception as exc:
                logger.warning("%s: read raised %r", self.camera_id, exc)
                frame = None
            if frame is None:
                if s.lossless and self._count > 0:  # frames and then none: the end of the file
                    self._end(grabber)
                    return
                failures += 1
                if failures >= s.max_read_failures:
                    self._fail(f"{failures} failed reads; re-opening")
                    self._safe_close(grabber)
                    grabber = None
                    self.reconnects += 1
                    self._stop.wait(s.reconnect_delay_s)
                else:
                    self._stop.wait(0.005)
                continue
            failures = 0
            if s.lossless:
                self._push_lossless(frame)
            else:
                self.push(frame)
        if grabber is not None:
            self._safe_close(grabber)

    # ------------------------------------------------------------------ lossless files
    def _push_lossless(self, frame: np.ndarray) -> None:
        """Deliver a frame of a file: stamped with the video's own time, and then wait until the consumer
        has taken enough of what was read, so that no frame is ever pushed out of the ring buffer."""
        if self._origin is None:
            self._origin = self._clock()
        self.push(frame, self._origin + self._count / (self._nominal_fps or 30.0))
        room = max(1, self._buffer.maxlen - 1)  # type: ignore[operator]
        with self._cond:
            while self.pending >= room and not self._stop.is_set():
                self._cond.wait(0.05)

    def _end(self, grabber: FrameGrabber) -> None:
        """The file has been read to its end (its frames may still be waiting to be taken)."""
        self._safe_close(grabber)
        self.ended = True
        self.status = self.ENDED
        logger.info("%s: end of file after %d frames", self.camera_id, self._count)
        with self._cond:
            self._cond.notify_all()

    def _fail(self, message: str) -> None:
        self.last_error = message
        self.status = self.OFFLINE
        logger.warning("%s: %s", self.camera_id, message)

    @staticmethod
    def _safe_close(grabber: FrameGrabber) -> None:
        try:
            grabber.close()
        except Exception:
            logger.debug("grabber close failed", exc_info=True)


class LiveCapture:
    """A set of cameras that share one wake-up condition (so a consumer can sleep until *any*
    camera delivers a frame instead of polling).  Cameras can be added and removed while it runs;
    ``streams`` is always a consistent snapshot, so readers never see the set change under them."""

    def __init__(self, streams: Mapping[str, CameraStream] = (), *, allow_empty: bool = False):
        if not streams and not allow_empty:
            raise ValueError("LiveCapture needs at least one camera")
        self._streams: dict[str, CameraStream] = dict(streams)
        self._lock = threading.RLock()
        self._started = False
        self.cond = threading.Condition()
        for s in self._streams.values():
            s._cond = self.cond

    @property
    def streams(self) -> dict[str, CameraStream]:
        """The cameras right now (a copy: adding / removing never disturbs a loop over it)."""
        with self._lock:
            return dict(self._streams)

    def start(self) -> None:
        with self._lock:
            self._started = True
            streams = list(self._streams.values())
        for s in streams:
            s.start()

    def add(self, stream: CameraStream) -> None:
        """Take a camera in (started at once when the capture is running)."""
        with self._lock:
            if stream.camera_id in self._streams:
                raise ValueError(f"camera {stream.camera_id!r} is already part of the capture")
            stream._cond = self.cond
            self._streams[stream.camera_id] = stream
            started = self._started
        if started:
            stream.start()

    def remove(self, camera_id: str, timeout: float = 3.0) -> CameraStream | None:
        """Stop a camera and let it go; ``None`` if there is no such camera."""
        with self._lock:
            stream = self._streams.pop(camera_id, None)
        if stream is not None:
            stream.stop(timeout)
        return stream

    def stop(self) -> None:
        with self._lock:
            self._started = False
            streams = list(self._streams.values())
        for s in streams:
            s._stop.set()
        for s in streams:
            s.stop()

    def wait(self, timeout: float) -> None:
        with self.cond:
            self.cond.wait(timeout)

    def status(self) -> dict[str, dict]:
        return {
            cid: {
                "status": s.status,
                "fps": round(s.fps, 2),
                "frames": s.frames_captured,
                "size": list(s.size),
                "reconnects": s.reconnects,
                "error": s.last_error,
            }
            for cid, s in self.streams.items()
        }


@dataclass
class ProbeResult:
    ok: bool
    size: tuple[int, int] = (0, 0)
    fps_reported: float = 0.0
    fps_measured: float = 0.0
    error: str | None = None


def probe_source(
    spec: SourceSpec, settings: CaptureSettings | None = None, seconds: float = 1.0
) -> ProbeResult:
    """Open ``spec``, read frames for about ``seconds`` and report what the device really does."""
    grabber = CvGrabber(spec, settings)
    try:
        grabber.open()
    except Exception as exc:
        return ProbeResult(False, error=str(exc))
    try:
        frames, first, last, size = 0, 0.0, 0.0, (0, 0)
        deadline = time.monotonic() + max(seconds, 0.2) + 2.0  # grace for slow start-up
        while time.monotonic() < deadline:
            img = grabber.read()
            now = time.monotonic()
            if img is None:
                continue
            if frames == 0:
                first, size = now, (img.shape[1], img.shape[0])
            frames, last = frames + 1, now
            if last - first >= seconds:
                break
        if frames == 0:
            return ProbeResult(
                False, grabber.size, grabber.fps, error="opened but delivered no frames"
            )
        measured = (frames - 1) / (last - first) if frames > 1 and last > first else 0.0
        return ProbeResult(True, size, grabber.fps, measured)
    finally:
        grabber.close()

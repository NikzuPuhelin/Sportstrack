"""Turn free-running cameras into synchronised frame sets (the live ``FrameSource``).

Live cameras are not genlocked: each one delivers frames on its own clock.  To triangulate, all
views must show the same instant, so for every output set we

1. pick the *reference instant* ``t_ref`` = the newest time at which **every** online camera
   already has a frame (so we never wait for a frame that is not coming),
2. take each camera's buffered frame nearest to ``t_ref``, and
3. report the leftover offset in ``CameraFrame.sub_frame_residual`` (in source frames), which the
   pipeline's :class:`~sportstrack.ingest.subframe.SubFrameCorrector` uses to move each camera's
   2D detections exactly onto ``t_ref``.

This is the same contract as the offline :class:`~sportstrack.ingest.SyncedVideoReader`, so every
downstream stage is identical for live and recorded footage.  A tracker slower than the cameras
simply gets the newest frames each time - latency stays bounded instead of growing.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable, Iterator

from ..types import CameraFrame, SyncedFrameSet
from .capture import LiveCapture, Snapshot

logger = logging.getLogger(__name__)


class LiveFrameSource:
    """Implements the pipeline's ``FrameSource`` protocol for a :class:`LiveCapture`."""

    def __init__(
        self,
        capture: LiveCapture,
        *,
        target_fps: float = 30.0,
        max_skew_s: float = 0.040,
        stale_after_s: float = 1.0,
        min_cameras: int = 2,
        stop: threading.Event | None = None,
        max_duration_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        epoch: float | None = None,
        aligned: bool = True,
    ):
        if target_fps <= 0:
            raise ValueError("target_fps must be > 0")
        self.capture = capture
        # aligned: every set shows the same instant in every camera (needed to triangulate).
        # not aligned: each camera simply contributes its newest unseen frame - for per-camera 2D
        # tracking, where free-running cameras of any rate (a 10 fps IP camera next to a 60 fps
        # webcam) must neither wait for each other nor be dropped for being out of step.
        self.aligned = aligned
        self.fps = float(target_fps)
        self.max_skew_s = max_skew_s
        self.stale_after_s = stale_after_s
        self.min_cameras = max(1, min_cameras)
        self.stop_event = stop or threading.Event()
        self.max_duration_s = max_duration_s
        self._clock = clock
        # Reference timeline = seconds since the source was created (the session start); raw
        # recordings and the tracking log share it, so they can be aligned afterwards.
        self.epoch = clock() if epoch is None else epoch
        self._last_ref: float | None = None
        self._index = 0
        self._used: dict[str, int] = {}
        self.sets_emitted = 0
        self.frames_dropped_by_skew = 0

    # ------------------------------------------------------------------ non-blocking core
    def poll(self) -> SyncedFrameSet | None:
        """The next set if one is ready, else ``None``.  Never blocks."""
        if not self.aligned:
            return self._poll_independent()
        now = self._clock()
        latest: dict[str, Snapshot] = {}
        for cid, stream in self.capture.streams.items():
            snap = stream.latest()
            if snap is not None and now - snap.timestamp <= self.stale_after_s:
                latest[cid] = snap  # cameras silent for longer than this are treated as offline
        if len(latest) < self.min_cameras:
            return None

        t_ref = min(s.timestamp for s in latest.values())
        if self._last_ref is not None and t_ref - self._last_ref < 0.75 / self.fps:
            return None  # not time for another set yet (caps the output rate at target_fps)

        frames: dict[str, CameraFrame] = {}
        chosen: dict[str, Snapshot] = {}
        for cid in latest:
            stream = self.capture.streams[cid]
            snap = stream.nearest(t_ref)
            if snap is None:
                continue
            if abs(snap.timestamp - t_ref) > self.max_skew_s:
                self.frames_dropped_by_skew += 1
                continue  # this camera cannot be aligned to t_ref (too slow / bursty)
            chosen[cid] = snap
        if len(chosen) < self.min_cameras:
            return None
        if all(self._used.get(cid) == s.index for cid, s in chosen.items()):
            return None  # nothing new since the last set

        for cid, snap in chosen.items():
            fps = self.capture.streams[cid].fps
            frames[cid] = CameraFrame(
                camera_id=cid,
                index=self._index,
                timestamp=t_ref - self.epoch,
                image=snap.image,
                source_index=snap.index,
                sub_frame_residual=(t_ref - snap.timestamp) * fps if fps > 0 else 0.0,
            )
            self._used[cid] = snap.index
        out = SyncedFrameSet(self._index, t_ref - self.epoch, frames)
        self._index += 1
        self._last_ref = t_ref
        self.sets_emitted += 1
        return out

    def _poll_independent(self) -> SyncedFrameSet | None:
        now = self._clock()
        streams = self.capture.streams
        fresh: dict[str, Snapshot] = {}
        for cid, stream in streams.items():
            if stream.lossless:  # a file read frame by frame: the next frame, whenever it is taken
                snap = stream.next_unconsumed()
                if snap is not None:
                    fresh[cid] = snap
                continue
            snap = stream.latest()
            if snap is None or now - snap.timestamp > self.stale_after_s:
                continue  # silent for too long: not connected as far as this set is concerned
            if self._used.get(cid) != snap.index:  # something this camera has not shown yet
                fresh[cid] = snap
        if len(fresh) < self.min_cameras:
            return None
        live = [s.timestamp for cid, s in fresh.items() if not streams[cid].lossless]
        # the set is stamped by the cameras that are live; a set of files alone has the time of the videos
        t_set = max(live) if live else max(s.timestamp for s in fresh.values())
        if live and self._last_ref is not None and t_set - self._last_ref < 0.75 / self.fps:
            return None  # caps the rate of sets at target_fps (every frame of a file is wanted: no cap)
        frames = {
            cid: CameraFrame(
                camera_id=cid,
                index=self._index,
                timestamp=snap.timestamp - self.epoch,
                image=snap.image,
                source_index=snap.index,
                sub_frame_residual=0.0,
            )
            for cid, snap in fresh.items()
        }
        self._used.update({cid: snap.index for cid, snap in fresh.items()})
        for cid, snap in fresh.items():
            if streams[cid].lossless:
                streams[cid].consume(snap.index)  # the reader may go on to the next frame
        out = SyncedFrameSet(self._index, t_set - self.epoch, frames)
        self._index += 1
        if live:
            self._last_ref = t_set
        self.sets_emitted += 1
        return out

    def all_finished(self) -> bool:
        """Every source is a file that has been tracked to its last frame: there is nothing more to come."""
        streams = self.capture.streams
        return bool(streams) and all(s.lossless and s.finished for s in streams.values())

    # ------------------------------------------------------------------ FrameSource protocol
    def __iter__(self) -> Iterator[SyncedFrameSet]:
        start = self._clock()
        while not self.stop_event.is_set():
            if self.max_duration_s is not None and self._clock() - start >= self.max_duration_s:
                return
            synced = self.poll()
            if synced is not None:
                yield synced
            elif not self.aligned and self.all_finished():
                return  # the videos have been tracked to their last frame
            else:
                self.capture.wait(0.05)

    def close(self) -> None:
        self.stop_event.set()
        self.capture.stop()

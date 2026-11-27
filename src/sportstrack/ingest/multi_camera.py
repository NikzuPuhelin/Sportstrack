"""Stage 1: frame-accurate multi-camera reader on a shared reference timeline."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from ..config import SyncConfig
from ..rig import CameraSpec
from ..types import CameraFrame, SyncedFrameSet
from .video_source import VideoSource


class SyncedVideoReader:
    """Yields :class:`SyncedFrameSet` objects covering the time span all cameras share.

    Reference time ``t`` maps to camera ``c`` at ``t + offset_c``; the nearest source frame is
    selected and the leftover fraction is reported as ``sub_frame_residual`` so later stages can
    interpolate (see :func:`sportstrack.ingest.sync.interpolate_pose2d`).  Source frame rates
    are never resampled; cameras with different fps (30 vs 60) are sampled onto ``self.fps``.
    """

    def __init__(self, cameras: Sequence[CameraSpec], sync: SyncConfig | None = None):
        sync = sync or SyncConfig()
        self._sources = {c.id: VideoSource(c.video) for c in cameras}
        self._offsets = {c.id: float(c.sync_offset_s) for c in cameras}
        self.fps = float(sync.target_fps or next(iter(self._sources.values())).fps)

        # Time span (reference clock) in which every camera has data.
        starts = [-self._offsets[c] for c in self._sources]
        ends = [s.duration_s - self._offsets[c] for c, s in self._sources.items()]
        self._t0 = max(0.0, *starts)
        self._t1 = min(ends)
        self._n = max(0, int((self._t1 - self._t0) * self.fps))

    def __len__(self) -> int:
        return self._n

    @property
    def camera_ids(self) -> list[str]:
        return list(self._sources)

    @property
    def frame_sizes(self) -> dict[str, tuple[int, int]]:
        """(width, height) of each camera's video; compare with the calibration's image_size."""
        return {c: s.size for c, s in self._sources.items()}

    def __iter__(self) -> Iterator[SyncedFrameSet]:
        for i in range(self._n):
            t = self._t0 + i / self.fps
            frames: dict[str, CameraFrame] = {}
            for cam_id, src in self._sources.items():
                idx_f = (t + self._offsets[cam_id]) * src.fps
                idx = min(max(int(round(idx_f)), 0), src.frame_count - 1)
                image = src.read_at(idx)
                if image is None:
                    return  # truncated / undecodable file: stop cleanly
                frames[cam_id] = CameraFrame(
                    camera_id=cam_id,
                    index=i,
                    timestamp=t,
                    image=image,
                    source_index=idx,
                    sub_frame_residual=idx_f - idx,
                )
            yield SyncedFrameSet(index=i, timestamp=t, frames=frames)

    def close(self) -> None:
        for s in self._sources.values():
            s.close()

"""One tracking file per source.

Every source that takes part in a session - a camera, a stream or a video file, whether it was there
from the start or joined later - writes its tracking data to a tracking file of its own,
``tracking_<source>.jsonl``, next to the session's ``tracking.jsonl`` (which holds all of them).  It is
a complete tracking log in the same format - read it with :class:`~sportstrack.export.TrackingLog` -
holding only that source's detections.  Its ``frame_index`` counts that source's own frames, and
``set_index`` says which frame set of ``tracking.jsonl`` a frame belongs to.

The file is opened with the source's first frame and finished (with its ``end`` record) when the source
leaves; a source that comes back continues in ``tracking_<source>_2.jsonl``.  Writing these files can
never stop the tracking: a source whose file cannot be written is logged once and skipped.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from pathlib import Path

from ..config import Config
from ..export import JsonlExporter, build_metadata
from ..types import FrameResult2D

logger = logging.getLogger(__name__)

_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def source_log_name(stem: str, segment: int = 1) -> str:
    """``tracking_<stem>.jsonl`` (``tracking_<stem>_2.jsonl`` for the second stretch of a source)."""
    return f"tracking_{stem}.jsonl" if segment <= 1 else f"tracking_{stem}_{segment}.jsonl"


class SourceLogs:
    """An ``Exporter`` that gives every source its own tracking file (see the module docstring)."""

    def __init__(
        self,
        out_dir: str | Path,
        cfg: Config,
        fps: float,
        *,
        device_of: Callable[[str], str] = lambda cid: "",
    ):
        self.out_dir = Path(out_dir)
        self._cfg, self._fps, self._device_of = cfg, fps, device_of
        self._writers: dict[str, JsonlExporter] = {}
        self._counts: dict[str, int] = {}  # frames written per source (over all its files)
        self._segments: dict[str, int] = {}
        self._stems: dict[str, str] = {}  # file-name stem -> source id (stems must stay unique)
        self._left: set[str] = set()  # sources that left: frames still on their way are dropped
        self._failed: set[str] = set()
        self._lock = threading.Lock()
        self.paths: dict[str, list[Path]] = {}  # source id -> its files, in order

    # ------------------------------------------------------------------ naming
    def _stem(self, cid: str) -> str:
        for stem, owner in self._stems.items():
            if owner == cid:
                return stem
        base = _UNSAFE.sub("_", cid).strip("._") or "source"
        stem, n = base, 2
        while stem in self._stems:
            stem, n = f"{base}-{n}", n + 1
        self._stems[stem] = cid
        return stem

    def file_of(self, cid: str) -> str | None:
        """The name of the file the source is being written to (or was last written to)."""
        files = self.paths.get(cid)
        return files[-1].name if files else None

    # ------------------------------------------------------------------ the exporter
    def _open(self, cid: str) -> JsonlExporter:  # caller holds the lock
        segment = self._segments.get(cid, 0) + 1
        path = self.out_dir / source_log_name(self._stem(cid), segment)
        device = self._device_of(cid)
        meta = build_metadata(self._cfg, [cid], self._fps)
        meta["live"] = {
            "mode": "2d",
            "devices": {cid: device},
            "source": {"id": cid, "file_segment": segment},
            "timeline": "seconds since session start (shared with tracking.jsonl and raw recordings)",
            "frame_index": "counts this source's frames; set_index is the frame set of tracking.jsonl",
        }
        writer = JsonlExporter(path, meta, mode="2d", cameras={cid: {"device": device}})
        writer.set_cameras({cid: {"device": device}})
        self._segments[cid] = segment
        self._writers[cid] = writer
        self.paths.setdefault(cid, []).append(path)
        return writer

    def write(self, result: FrameResult2D) -> None:
        for cid, obs in result.cameras.items():
            with self._lock:
                if cid in self._left or cid in self._failed:
                    continue
                try:
                    writer = self._writers.get(cid) or self._open(cid)
                except OSError:
                    logger.exception("%s: cannot write its tracking file; skipping it", cid)
                    self._failed.add(cid)
                    continue
                n = self._counts.get(cid, 0)
                self._counts[cid] = n + 1
            try:
                when = (result.camera_timestamps or {}).get(cid, result.timestamp)
                writer.write(FrameResult2D(n, when, {cid: obs}, set_index=result.frame_index))
            except (OSError, ValueError):  # (ValueError: the file was closed as the source left)
                with self._lock:
                    if cid in self._left:
                        continue
                    self._failed.add(cid)
                logger.exception("%s: writing its tracking file failed; skipping it", cid)

    # ------------------------------------------------------------------ sources joining and leaving
    def begin(self, cid: str) -> None:
        """A source (re)joined: its frames are written again, to a new file if it left before."""
        with self._lock:
            self._left.discard(cid)

    def finish(self, cid: str) -> None:
        """A source left: finish its file.  Frames of it that are still being processed are dropped."""
        with self._lock:
            writer = self._writers.pop(cid, None)
            self._left.add(cid)
        if writer is not None:
            writer.close()

    def close(self) -> None:
        with self._lock:
            writers, self._writers = list(self._writers.values()), {}
        for writer in writers:
            writer.close()

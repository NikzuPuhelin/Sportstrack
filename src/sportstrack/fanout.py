"""Per-camera fan-out shared by the 3D pipeline and the 2D live pipeline.

Runs one callable per camera - sequentially, or concurrently on a thread pool - and isolates
failures: one camera raising (a corrupt frame, a CUDA hiccup) yields no detections from that
camera for that frame instead of killing the whole session.  Only a camera that fails
``max_failures`` frames *in a row* aborts the run.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

from .types import CameraFrame

logger = logging.getLogger(__name__)
T = TypeVar("T")


class CameraFailureError(RuntimeError):
    """A camera's detector failed too many frames in a row; the run cannot continue sensibly."""


class CameraFanout:
    def __init__(self, workers: int = 1, max_failures: int = 30):
        self.max_failures = max_failures
        self._failures: dict[tuple[str, str], int] = {}
        self._pool = (
            ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cam")
            if workers > 1
            else None
        )

    def run(
        self,
        stage: str,
        frames: Mapping[str, CameraFrame],
        fn: Callable[[str, CameraFrame], list[T]],
    ) -> dict[str, list[T]]:
        def guarded(cid: str, frame: CameraFrame) -> list[T]:
            key = (stage, cid)
            try:
                out = fn(cid, frame)
            except Exception as exc:
                n = self._failures[key] = self._failures.get(key, 0) + 1
                logger.warning(
                    "%s/%s failed on frame %d (%d in a row): %r", stage, cid, frame.index, n, exc
                )
                if n >= self.max_failures:
                    raise CameraFailureError(
                        f"{stage}/{cid} failed {n} consecutive frames; last error: {exc!r}"
                    ) from exc
                return []
            self._failures[key] = 0
            return out

        if self._pool is None:
            return {cid: guarded(cid, f) for cid, f in frames.items()}
        futures = {cid: self._pool.submit(guarded, cid, f) for cid, f in frames.items()}
        return {cid: fut.result() for cid, fut in futures.items()}

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)

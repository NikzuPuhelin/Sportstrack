"""Random-access video reader on top of OpenCV (FFmpeg backend)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class VideoSource:
    """Reads frames by index, skipping forward cheaply for the common sequential case."""

    _MAX_SKIP = 30  # beyond this many frames, seeking beats grabbing

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise OSError(f"cannot open video: {self.path}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        if not self.fps > 0:
            raise OSError(f"{self.path}: container reports no frame rate")
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.size = (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self._pos = 0  # index of the next frame cap.read() would return

    @property
    def duration_s(self) -> float:
        return self.frame_count / self.fps

    def read_at(self, index: int) -> np.ndarray | None:
        """Return frame ``index`` (BGR) or ``None`` if out of range / undecodable."""
        if index < 0 or index >= self.frame_count:
            return None
        if index != self._pos:
            ahead = index - self._pos
            if 0 < ahead <= self._MAX_SKIP:
                for _ in range(ahead):
                    self._cap.grab()
            else:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            self._pos = index
        ok, frame = self._cap.read()
        if not ok:
            return None
        self._pos += 1
        return frame

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

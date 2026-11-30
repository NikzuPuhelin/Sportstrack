"""Writing video with OpenCV: the codec code and the check that a writer really opened, in one place.

``cv2.VideoWriter`` does not raise when it cannot write - it returns a writer that silently drops every frame -
so every writer in the package is opened here, and a missing encoder is an error that names the file.
"""

from __future__ import annotations

from pathlib import Path

import cv2


class VideoWriterError(RuntimeError):
    """OpenCV cannot write this file (no usable encoder for the codec, or the folder is not writable)."""


def fourcc(codec: str) -> int:
    """OpenCV's FOURCC code for a codec name such as ``"mp4v"`` or ``"MJPG"`` (cut or padded to four characters)."""
    return cv2.VideoWriter.fourcc(*codec[:4].ljust(4))


def open_video_writer(
    path: str | Path, fps: float, size: tuple[int, int], codec: str = "mp4v"
) -> cv2.VideoWriter:
    """An open ``cv2.VideoWriter`` for frames of ``size`` = (width, height), or :class:`VideoWriterError`."""
    writer = cv2.VideoWriter(str(path), fourcc(codec), fps, size)
    if not writer.isOpened():
        writer.release()
        raise VideoWriterError(f"cannot write {path}: OpenCV has no usable {codec!r} encoder")
    return writer


__all__ = ["VideoWriterError", "fourcc", "open_video_writer"]

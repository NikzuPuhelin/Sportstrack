"""Reading frames of the footage and writing control videos.

Video models and their tooling read these files, so they are written as H.264 (``yuv420p``, which every decoder
takes) when ``ffmpeg`` is installed, and as MPEG-4 part 2 through OpenCV otherwise.  Control videos are written
at high quality: a thin coloured line must survive the codec.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..video import VideoWriterError, open_video_writer


class VideoError(RuntimeError):
    """A video cannot be read or written (the message says why)."""


# ----------------------------------------------------------------------------- reading


@dataclass
class SourceVideo:
    """The real footage, and how its time relates to the tracking's: ``video_time = log_time - start_s``."""

    path: Path
    fps: float
    n_frames: int
    size: tuple[int, int]
    start_s: float = 0.0

    @classmethod
    def open(cls, path: str | Path, start_s: float = 0.0) -> SourceVideo:
        p = Path(path)
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise VideoError(f"cannot open the video {p}")
        info = cls(
            p,
            float(cap.get(cv2.CAP_PROP_FPS)) or 30.0,
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))),
            float(start_s),
        )
        cap.release()
        return info

    def index_at(self, t: float) -> int:
        """The frame of the video shown at log time ``t``."""
        return int(min(max(round((t - self.start_s) * self.fps), 0), max(self.n_frames - 1, 0)))

    def frames(self, indices: Iterable[int]) -> dict[int, np.ndarray]:
        return read_frames(self.path, indices)


def read_frames(path: str | Path, indices: Iterable[int]) -> dict[int, np.ndarray]:
    """The frames with these indices (BGR), read in one pass."""
    want = sorted({int(i) for i in indices})
    if not want:
        return {}
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError(f"cannot open the video {path}")
    out: dict[int, np.ndarray] = {}
    try:
        pos = want[0]
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        wanted = set(want)
        last = want[-1]
        while pos <= last:
            if pos in wanted:
                ok, img = cap.read()
                if not ok:
                    break
                out[pos] = img
            elif not cap.grab():
                break
            pos += 1
    finally:
        cap.release()
    return out


def crop_resize(
    img: np.ndarray, window: tuple[float, float, float, float] | None, size: tuple[int, int]
) -> np.ndarray:
    """The part ``window`` (x0, y0, x1, y1 in the picture's pixels; ``None`` = all of it) at ``size``."""
    h, w = img.shape[:2]
    if window is not None:
        x0, y0, x1, y1 = window
        xi0, yi0 = round(max(0.0, x0)), round(max(0.0, y0))
        xi1, yi1 = round(min(float(w), x1)), round(min(float(h), y1))
        if xi1 - xi0 >= 2 and yi1 - yi0 >= 2:
            img = img[yi0:yi1, xi0:xi1]
    shrinking = size[0] < img.shape[1]
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)


# ----------------------------------------------------------------------------- writing


def _has_x264() -> bool:
    exe = shutil.which("ffmpeg")
    if exe is None:
        return False
    try:
        out = subprocess.run(
            [exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return "libx264" in out


class VideoSink:
    """Write frames (BGR ``uint8``, all of ``size``) to an ``.mp4``: ``with VideoSink(path, size, fps) as v: v.write(f)``.

    ``codec``: ``auto`` (H.264 through ffmpeg when it can, else MPEG-4), ``h264`` (an error when it cannot) or
    ``mp4v``.  ``comment`` goes into the file's metadata (ffmpeg only) - provenance for what a replay is made of."""

    def __init__(
        self,
        path: str | Path,
        size: tuple[int, int],
        fps: float,
        *,
        codec: str = "auto",
        comment: str | None = None,
        crf: int = 14,
    ):
        if codec not in ("auto", "h264", "mp4v"):
            raise ValueError("codec must be auto, h264 or mp4v")
        self.path, self.size, self.fps = Path(path), (int(size[0]), int(size[1])), float(fps)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.frames = 0
        self._proc: subprocess.Popen | None = None
        self._cv: cv2.VideoWriter | None = None
        want_h264 = codec in ("auto", "h264")
        if want_h264 and _has_x264():
            w, h = self.size
            cmd = [
                shutil.which("ffmpeg") or "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{w}x{h}", "-r", f"{self.fps:g}", "-i", "-", "-an", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "fast", "-movflags", "+faststart",
                *(["-metadata", f"comment={comment}"] if comment else []), str(self.path),
            ]  # fmt: skip
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        elif codec == "h264":
            raise VideoError("H.264 needs the ffmpeg binary with libx264")
        else:
            try:
                self._cv = open_video_writer(self.path, self.fps, self.size)
            except VideoWriterError as exc:
                raise VideoError(str(exc)) from exc

    @property
    def codec(self) -> str:
        return "h264" if self._proc is not None else "mpeg4"

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.size[0] or frame.shape[0] != self.size[1]:
            raise VideoError(
                f"frame is {frame.shape[1]}x{frame.shape[0]}, the video is {self.size[0]}x{self.size[1]}"
            )
        data = np.ascontiguousarray(frame, dtype=np.uint8)
        if self._proc is not None:
            assert self._proc.stdin is not None
            try:
                self._proc.stdin.write(data.tobytes())
            except BrokenPipeError as exc:
                err = self._proc.stderr.read().decode(errors="replace") if self._proc.stderr else ""
                raise VideoError(
                    f"ffmpeg stopped while writing {self.path}: {err.strip()}"
                ) from exc
        else:
            assert self._cv is not None
            self._cv.write(data)
        self.frames += 1

    def close(self) -> None:
        if self._proc is not None:
            assert self._proc.stdin is not None
            self._proc.stdin.close()
            err = self._proc.stderr.read().decode(errors="replace") if self._proc.stderr else ""
            code = self._proc.wait()
            self._proc = None
            if code != 0:
                raise VideoError(f"ffmpeg could not finish {self.path}: {err.strip()}")
        if self._cv is not None:
            self._cv.release()
            self._cv = None

    def __enter__(self) -> VideoSink:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def write_png_sequence(
    frames: Iterable[np.ndarray], folder: str | Path, stem: str = "frame"
) -> list[Path]:
    """Lossless pictures ``frame_00000.png`` ... for pipelines that read an image sequence."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for i, f in enumerate(frames):
        p = folder / f"{stem}_{i:05d}.png"
        cv2.imwrite(str(p), f)
        out.append(p)
    return out


def probe(path: str | Path) -> dict[str, float | int]:
    """Frame count, fps and size of a video, as OpenCV reads it."""
    info = SourceVideo.open(path)
    return {"frames": info.n_frames, "fps": info.fps, "width": info.size[0], "height": info.size[1]}


__all__ = [
    "SourceVideo",
    "VideoError",
    "VideoSink",
    "crop_resize",
    "probe",
    "read_frames",
    "write_png_sequence",
]

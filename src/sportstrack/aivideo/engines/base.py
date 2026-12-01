"""What every engine shares: the job it is given per clip, the errors, and reading and writing the frames.

An engine generates the clips of a pack on this machine (``local``: a video model through ``diffusers``) or through
something that already runs (``comfy``: a ComfyUI server).  ``sportstrack aivideo run --engine ...`` gives each clip
to it as a :class:`ClipJob` and stitches what comes out, exactly as it does for a command of your own.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from ..videoio import VideoSink


class EngineError(RuntimeError):
    """The engine cannot generate (the message says why and what to do)."""


@dataclass
class ClipJob:
    """One clip of a pack, with everything an engine may want of it."""

    index: int
    name: str
    seed: int
    frames: int
    fps: float
    size: tuple[int, int]
    prompt: str
    negative: str
    out: Path
    clip_dir: Path
    controls: dict[str, Path] = field(
        default_factory=dict
    )  # pose, depth, boxes, proxy, trail, topdown, source
    first_frame: Path | None = None
    first_frame_index: int = (
        0  # the frame of this clip that `first_frame` shows (a chained one lies on the overlap)
    )
    references: list[Path] = field(default_factory=list)  # one crop per main player
    movement: str = ""  # what the tracking measured: the players', the ball's and the camera's movement, in sentences
    quality: float | None = None  # how well tracked the clip is: clip.json's suitability, 0..1
    values: dict[str, str] = field(
        default_factory=dict
    )  # all the placeholders of a command template

    @classmethod
    def from_values(cls, values: dict[str, str]) -> ClipJob:
        d = Path(values["clip_dir"])
        controls = {
            k: Path(values[k])
            for k in ("pose", "depth", "boxes", "proxy", "trail", "topdown", "source")
            if k in values
        }
        first = values.get("first_frame") or ""
        refs = sorted((d / "reference").glob("*.png")) if (d / "reference").is_dir() else []
        return cls(
            index=int(values["index"]), name=d.name, seed=int(values["seed"]), frames=int(values["frames"]), fps=float(values["fps"]),
            size=(int(values["width"]), int(values["height"])), prompt=values["prompt"], negative=values.get("negative", ""),
            out=Path(values["out"]), clip_dir=d, controls=controls, first_frame=Path(first) if first else None,
            first_frame_index=int(values.get("first_frame_index") or 0), references=refs,
            movement=values.get("movement", ""),
            quality=float(values["suitability"]) if values.get("suitability") else None, values=dict(values),
        )  # fmt: skip


class Engine(Protocol):
    """Generates the clips of a pack: ``start`` once (load the model), ``generate`` per clip, ``close`` at the end."""

    name: str

    def describe(self) -> str: ...

    def start(self, manifest: dict[str, Any]) -> None: ...

    def generate(self, job: ClipJob) -> None: ...

    def close(self) -> None: ...


Progress = Callable[[str], None]


# ----------------------------------------------------------------------------- frames


def read_frames(
    path: str | Path, size: tuple[int, int], count: int | None = None
) -> list[np.ndarray]:
    """The frames of a video as RGB ``uint8`` pictures of ``size`` (width, height); ``count`` pads with the last
    frame or cuts, so the engine gets exactly the clip's length."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise EngineError(f"cannot open the control video {path}")
    out: list[np.ndarray] = []
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if (img.shape[1], img.shape[0]) != tuple(size):
                shrink = size[0] * size[1] < img.shape[0] * img.shape[1]
                img = cv2.resize(
                    img, tuple(size), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR
                )
            out.append(np.ascontiguousarray(img[:, :, ::-1]))
    finally:
        cap.release()
    if not out:
        raise EngineError(f"the control video {path} has no frames")
    if count is not None:
        out = out[:count] + [out[-1]] * max(0, count - len(out))
    return out


def read_image(path: str | Path, size: tuple[int, int] | None = None) -> np.ndarray:
    """A picture as RGB ``uint8``, scaled to fit inside ``size`` (width, height) on a white ground when given."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise EngineError(f"cannot read the picture {path}")
    img = np.ascontiguousarray(img[:, :, ::-1])
    if size is None:
        return img
    h, w = img.shape[:2]
    scale = min(size[0] / w, size[1] / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    canvas = np.full((size[1], size[0], 3), 255, np.uint8)
    y0, x0 = (size[1] - nh) // 2, (size[0] - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = small
    return canvas


def frames_look_blank(frames: list[np.ndarray]) -> bool:
    """All black, or one flat colour: what a model that overflowed (or a card whose fp16 is broken) writes."""
    if not frames:
        return True
    sample = np.stack(frames[:: max(1, len(frames) // 8)])
    return bool(sample.max() < 4 or float(sample.std()) < 1.0)


def write_frames(
    frames: list[np.ndarray],
    path: str | Path,
    size: tuple[int, int],
    fps: float,
    *,
    comment: str,
    codec: str = "auto",
) -> None:
    """RGB ``uint8`` frames -> an mp4 of ``size`` (they are scaled to it)."""
    with VideoSink(path, size, fps, codec=codec, comment=comment) as sink:
        for f in frames:
            if (f.shape[1], f.shape[0]) != tuple(size):
                shrink = size[0] * size[1] < f.shape[0] * f.shape[1]
                f = cv2.resize(
                    f, tuple(size), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LANCZOS4
                )
            sink.write(np.ascontiguousarray(f[:, :, ::-1]))


__all__ = [
    "ClipJob",
    "Engine",
    "EngineError",
    "Progress",
    "frames_look_blank",
    "read_frames",
    "read_image",
    "write_frames",
]

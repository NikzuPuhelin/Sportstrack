"""Stage 1: dual-resolution preprocessing geometry.

Stream A (pose)       -> 640x640 letterbox, maximises GPU throughput.
Stream B (equipment)  -> 1280x1280 letterbox, or SAHI-style overlapping tiles so tiny objects
                         (tennis balls, shuttlecocks, golf balls) keep enough pixels.

Ultralytics letterboxes internally when given a full frame plus ``imgsz``, so the detector
wrappers do not need these helpers.  They are provided for the cases where you run outside
Ultralytics (a TensorRT engine, ONNX Runtime) or want to pre-crop regions of interest, and they
keep the coordinate round-trip (model space <-> source pixels) in one tested place.
"""

from __future__ import annotations

import cv2
import numpy as np


def letterbox(
    image: np.ndarray, size: int = 640, color: int = 114
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Aspect-preserving resize onto a ``size``x``size`` canvas. Returns (canvas, scale, (pad_x, pad_y))."""
    h, w = image.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (nw, nh), interpolation=interp)
    canvas = np.full((size, size, *image.shape[2:]), color, dtype=image.dtype)
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas[py : py + nh, px : px + nw] = resized
    return canvas, scale, (px, py)


def unletterbox_points(points: np.ndarray, scale: float, pad: tuple[int, int]) -> np.ndarray:
    """Map (N, 2) points from letterboxed-canvas pixels back to source-image pixels."""
    return (np.asarray(points, dtype=float) - np.asarray(pad, dtype=float)) / scale


def slice_boxes(
    height: int, width: int, slice_size: int = 640, overlap_ratio: float = 0.2
) -> list[tuple[int, int, int, int]]:
    """Overlapping square tiles (x0, y0, x1, y1) covering the whole frame (SAHI-style)."""
    stride = max(1, int(slice_size * (1.0 - overlap_ratio)))

    def starts(length: int) -> list[int]:
        if length <= slice_size:
            return [0]
        s = list(range(0, length - slice_size + 1, stride))
        if s[-1] + slice_size < length:
            s.append(length - slice_size)
        return s

    return [
        (x0, y0, min(x0 + slice_size, width), min(y0 + slice_size, height))
        for y0 in starts(height)
        for x0 in starts(width)
    ]

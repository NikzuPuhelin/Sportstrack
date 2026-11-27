"""Appearance features for cross-camera Re-ID.

The default encoder is a cheap, dependency-free HSV colour histogram of the player's torso
(jersey colour): enough to disambiguate teams and often individuals.  It is a baseline, not a
real Re-ID model.  Players in identical kit need an OSNet / torchreid-style encoder, which can be
dropped in behind the same ``AppearanceEncoder`` protocol.
"""

from __future__ import annotations

import cv2
import numpy as np


class ColorHistogramEncoder:
    def __init__(self, h_bins: int = 16, s_bins: int = 8):
        self.h_bins, self.s_bins = h_bins, s_bins

    def embed(self, image: np.ndarray, bbox_xyxy: np.ndarray) -> np.ndarray | None:
        h_img, w_img = image.shape[:2]
        x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
        w, h = x2 - x1, y2 - y1
        # Torso: upper-middle part of the person box (avoids legs, ground and background).
        tx1, tx2 = int(max(0, x1 + 0.2 * w)), int(min(w_img, x2 - 0.2 * w))
        ty1, ty2 = int(max(0, y1 + 0.15 * h)), int(min(h_img, y1 + 0.55 * h))
        if tx2 - tx1 < 4 or ty2 - ty1 < 4:
            return None
        hsv = cv2.cvtColor(image[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [self.h_bins, self.s_bins], [0, 180, 0, 256])
        vec = self._smooth(hist.astype(np.float64)).reshape(-1)
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else None

    @staticmethod
    def _smooth(hist: np.ndarray, pad: int = 2, sigma: float = 1.0) -> np.ndarray:
        """Blur the 2D histogram so near-identical colours land on overlapping mass.

        Hard bins make two almost identical jerseys (or one jersey under two cameras' white
        balance) look maximally different when they straddle a bin edge.  Hue is circular, so
        it wraps around; saturation does not.
        """
        padded = np.pad(hist, ((pad, pad), (0, 0)), mode="wrap")
        padded = np.pad(padded, ((0, 0), (pad, pad)), mode="edge")
        blurred = cv2.GaussianBlur(padded, (0, 0), sigma)
        return blurred[pad:-pad, pad:-pad]


def reid_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Appearance distance in [0, 1] (0.5 * (1 - cosine)); 0 when either feature is missing."""
    if a is None or b is None:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return 0.5 * (1.0 - float(np.dot(a, b)) / denom)

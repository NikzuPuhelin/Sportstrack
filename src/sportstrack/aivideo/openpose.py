"""The OpenPose skeleton picture that pose-conditioned video models are trained on.

ControlNet-OpenPose, AnimateDiff pose control, VACE's pose task, UniAnimate, MimicMotion and similar take a
picture (a video, frame by frame) in which every person is drawn the same way: 18 joints, 17 limbs, each in its
own colour, on black.  The colours are how the model tells left from right and arm from leg, so they must be
these exactly - the palette and the drawing order follow the reference drawing routine of OpenPose (as
reproduced in ``controlnet_aux``): limbs as filled ellipses, darkened to 60 %, then the joints as full-colour dots.

Our detectors give the 17 COCO keypoints; OpenPose's 18 are the same plus a neck, which is the midpoint of the
shoulders.  There are no hands, feet or face contours (the models draw those themselves).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

# OpenPose body-18 order -> our COCO-17 index (None: the neck, made from the shoulders)
OP_FROM_COCO: tuple[int | None, ...] = (
    0,
    None,
    6,
    8,
    10,
    5,
    7,
    9,
    12,
    14,
    16,
    11,
    13,
    15,
    2,
    1,
    4,
    3,
)
OP_NAMES = (
    "nose", "neck", "right_shoulder", "right_elbow", "right_wrist", "left_shoulder", "left_elbow", "left_wrist",
    "right_hip", "right_knee", "right_ankle", "left_hip", "left_knee", "left_ankle", "right_eye", "left_eye",
    "right_ear", "left_ear",
)  # fmt: skip
# the 17 limbs, as 1-based pairs of body-18 joints (OpenPose's ``limbSeq``)
OP_LIMBS: tuple[tuple[int, int], ...] = (
    (2, 3), (2, 6), (3, 4), (4, 5), (6, 7), (7, 8), (2, 9), (9, 10), (10, 11), (2, 12), (12, 13), (13, 14),
    (2, 1), (1, 15), (15, 17), (1, 16), (16, 18),
)  # fmt: skip
OP_COLORS_RGB: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
    (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
    (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85),
)  # fmt: skip


def coco_to_openpose(
    kp: np.ndarray, conf: np.ndarray, min_conf: float = 0.3
) -> tuple[np.ndarray, np.ndarray]:
    """COCO-17 ``kp`` (17, 2) and ``conf`` (17,) -> OpenPose body-18 points (18, 2) and a validity mask (18,)."""
    pts = np.full((18, 2), np.nan)
    ok = np.zeros(18, bool)
    good = np.isfinite(kp[:, 0]) & np.isfinite(kp[:, 1]) & (np.asarray(conf) >= min_conf)
    for j, c in enumerate(OP_FROM_COCO):
        if c is not None and good[c]:
            pts[j], ok[j] = kp[c], True
    if good[5] and good[6]:  # the neck
        pts[1], ok[1] = (kp[5] + kp[6]) / 2.0, True
    return pts, ok


def draw_people(
    canvas: np.ndarray,
    people: list[tuple[np.ndarray, np.ndarray]],
    stick: float = 4.0,
    radius: float | None = None,
) -> np.ndarray:
    """Draw ``people`` (each ``(points (18, 2), valid (18,))``) into the BGR ``canvas`` and return it.

    Every person's limb ``i`` is drawn before anybody's limb ``i + 1`` (OpenPose's order); ``stick`` is the
    half-thickness of a limb in pixels (4 in the reference at 512 px) and ``radius`` the joints' radius."""
    h, w = canvas.shape[:2]
    stick_i = max(1, round(stick))
    rad = max(1, round(radius if radius is not None else stick))
    limbs_bgr = [c[::-1] for c in OP_COLORS_RGB]
    for i, (a, b) in enumerate(OP_LIMBS):
        for pts, ok in people:
            if not (ok[a - 1] and ok[b - 1]):
                continue
            (x0, y0), (x1, y1) = pts[a - 1], pts[b - 1]
            if max(abs(x0), abs(x1), abs(y0), abs(y1)) > 8 * max(h, w):
                continue  # a wild point from a bad detection
            length = math.hypot(x1 - x0, y1 - y0)
            angle = math.degrees(math.atan2(y0 - y1, x0 - x1))
            poly = cv2.ellipse2Poly(
                (int((x0 + x1) / 2.0), int((y0 + y1) / 2.0)),
                (max(1, int(length / 2)), stick_i),
                int(angle),
                0,
                360,
                1,
            )
            cv2.fillConvexPoly(canvas, poly, limbs_bgr[i])
    canvas = (canvas * 0.6).astype(np.uint8)
    for j in range(18):
        for pts, ok in people:
            if ok[j] and abs(pts[j, 0]) < 8 * max(h, w) and abs(pts[j, 1]) < 8 * max(h, w):
                cv2.circle(
                    canvas, (int(pts[j, 0]), int(pts[j, 1])), rad, limbs_bgr[j], thickness=-1
                )
    return canvas

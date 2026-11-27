"""COCO-17 skeleton definition shared by detection, fusion, kinematics and viz."""

from __future__ import annotations

import numpy as np

COCO_KEYPOINTS: tuple[str, ...] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
NUM_KEYPOINTS = len(COCO_KEYPOINTS)
KP: dict[str, int] = {name: i for i, name in enumerate(COCO_KEYPOINTS)}

# Bone connectivity used for wireframe rendering.
COCO_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),                  # head
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),         # shoulders + arms
    (5, 11), (6, 12), (11, 12),                      # torso
    (11, 13), (13, 15), (12, 14), (14, 16),          # legs
)  # fmt: skip

# Joint angle = angle at the middle keypoint of (a, vertex, c), in degrees.
# COCO-17 has no foot/toe keypoints, so ankle angles are intentionally absent.
JOINT_ANGLES: dict[str, tuple[str, str, str]] = {
    "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
    "left_shoulder": ("left_elbow", "left_shoulder", "left_hip"),
    "right_shoulder": ("right_elbow", "right_shoulder", "right_hip"),
    "left_hip": ("left_shoulder", "left_hip", "left_knee"),
    "right_hip": ("right_shoulder", "right_hip", "right_knee"),
    "left_knee": ("left_hip", "left_knee", "left_ankle"),
    "right_knee": ("right_hip", "right_knee", "right_ankle"),
}

# Keypoints that can touch equipment (spec: "player wrist/ankle keypoints").
CONTACT_KEYPOINTS: tuple[str, ...] = ("left_wrist", "right_wrist", "left_ankle", "right_ankle")
ROOT_KEYPOINTS: tuple[str, ...] = ("left_hip", "right_hip")


def root_position(keypoints_xyz: np.ndarray) -> np.ndarray | None:
    """Player root = mean of the hips; falls back to the mean of all finite keypoints."""
    pts = np.asarray(keypoints_xyz, dtype=float)[:, :3]
    hips = pts[[KP[n] for n in ROOT_KEYPOINTS]]
    hips = hips[np.isfinite(hips).all(axis=1)]
    if len(hips):
        return hips.mean(axis=0)
    finite = pts[np.isfinite(pts).all(axis=1)]
    if len(finite):
        return finite.mean(axis=0)
    return None


def standing_height_offsets() -> np.ndarray:
    """Typical height of each keypoint relative to the hip midpoint for an upright adult (metres).

    Used to place a keypoint seen by a *single* camera: its ray is intersected with the horizontal
    plane at (hip height + this offset), which is where that body part actually is.
    """
    heights = {
        "nose": 1.62, "left_eye": 1.66, "right_eye": 1.66, "left_ear": 1.63, "right_ear": 1.63,
        "left_shoulder": 1.45, "right_shoulder": 1.45, "left_elbow": 1.17, "right_elbow": 1.17,
        "left_wrist": 0.92, "right_wrist": 0.92, "left_hip": 0.95, "right_hip": 0.95,
        "left_knee": 0.50, "right_knee": 0.50, "left_ankle": 0.08, "right_ankle": 0.08,
    }  # fmt: skip
    return np.array([heights[n] - 0.95 for n in COCO_KEYPOINTS])

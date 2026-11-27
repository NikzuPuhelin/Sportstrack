"""Stage 2a: intrinsic calibration (focal lengths, principal point, lens distortion).

Spec: "checkerboard/charuco pattern captures via cv2.calibrateCamera".
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from .camera import Intrinsics


class IntrinsicCalibrationError(RuntimeError):
    pass


def checkerboard_object_points(cols: int, rows: int, square_size_m: float) -> np.ndarray:
    """3D corner grid (cols*rows, 3) on the Z=0 plane; ``cols``/``rows`` count *inner* corners."""
    grid = np.zeros((rows * cols, 3), dtype=np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return grid * float(square_size_m)


def calibrate_from_corners(
    object_points: Sequence[np.ndarray],
    image_points: Sequence[np.ndarray],
    image_size: tuple[int, int],
    flags: int = 0,
    min_views: int = 5,
) -> tuple[Intrinsics, float]:
    """Run ``cv2.calibrateCamera`` on already-detected corners. Returns (intrinsics, RMS px)."""
    if len(object_points) != len(image_points):
        raise IntrinsicCalibrationError("object_points and image_points differ in length")
    if len(object_points) < min_views:
        raise IntrinsicCalibrationError(
            f"need at least {min_views} usable views, got {len(object_points)}; "
            "capture the board at varied positions and tilts"
        )
    obj = [np.asarray(o, dtype=np.float32).reshape(-1, 3) for o in object_points]
    img = [np.asarray(i, dtype=np.float32).reshape(-1, 1, 2) for i in image_points]
    result = cv2.calibrateCamera(
        obj, img, tuple(int(s) for s in image_size), None, None, flags=flags
    )
    rms, K, dist = float(result[0]), result[1], result[2]
    return Intrinsics((int(image_size[0]), int(image_size[1])), K, dist.reshape(-1)), rms


def detect_checkerboard(gray: np.ndarray, pattern_size: tuple[int, int]) -> np.ndarray | None:
    """Detect + sub-pixel refine inner corners; ``pattern_size`` = (cols, rows)."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


def calibrate_from_images(
    image_paths: Sequence[str | Path],
    pattern_size: tuple[int, int],
    square_size_m: float,
) -> tuple[Intrinsics, float, list[Path]]:
    """Detect a checkerboard in each image and calibrate. Returns (intrinsics, RMS, used paths)."""
    template = checkerboard_object_points(*pattern_size, square_size_m)
    obj, img, used = [], [], []
    size: tuple[int, int] | None = None
    for p in image_paths:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        h, w = gray.shape[:2]
        if size is None:
            size = (w, h)
        elif size != (w, h):
            raise IntrinsicCalibrationError(f"{p}: image size {(w, h)} differs from {size}")
        corners = detect_checkerboard(gray, pattern_size)
        if corners is not None:
            obj.append(template)
            img.append(corners)
            used.append(Path(p))
    if size is None:
        raise IntrinsicCalibrationError("no readable images")
    intr, rms = calibrate_from_corners(obj, img, size)
    return intr, rms, used


def make_charuco_board(
    squares_xy: tuple[int, int],
    square_size_m: float,
    marker_size_m: float,
    dictionary: str = "DICT_5X5_100",
) -> cv2.aruco.CharucoBoard:
    """Build a ChArUco board; ``squares_xy`` counts squares (not inner corners)."""
    dict_id = getattr(cv2.aruco, dictionary, None)
    if dict_id is None:
        raise IntrinsicCalibrationError(f"unknown ArUco dictionary {dictionary!r}")
    if marker_size_m >= square_size_m:
        raise IntrinsicCalibrationError("marker_size_m must be smaller than square_size_m")
    return cv2.aruco.CharucoBoard(
        tuple(int(v) for v in squares_xy),
        float(square_size_m),
        float(marker_size_m),
        cv2.aruco.getPredefinedDictionary(dict_id),
    )


def calibrate_from_charuco(
    image_paths: Sequence[str | Path],
    squares_xy: tuple[int, int],
    square_size_m: float,
    marker_size_m: float,
    dictionary: str = "DICT_5X5_100",
    min_corners: int = 6,
) -> tuple[Intrinsics, float, list[Path]]:
    """Calibrate from ChArUco board photos. Returns (intrinsics, RMS px, used paths).

    ChArUco corners are identified by ID, so - unlike a plain checkerboard - views where the
    board is partly occluded, cropped or at a steep angle still contribute.  Requires OpenCV
    >= 4.7 (``cv2.aruco.CharucoDetector``).
    """
    board = make_charuco_board(squares_xy, square_size_m, marker_size_m, dictionary)
    detector = cv2.aruco.CharucoDetector(board)
    board_corners = board.getChessboardCorners()  # (N, 3) metres, indexed by corner id
    obj, img, used = [], [], []
    size: tuple[int, int] | None = None
    for p in image_paths:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        h, w = gray.shape[:2]
        if size is None:
            size = (w, h)
        elif size != (w, h):
            raise IntrinsicCalibrationError(f"{p}: image size {(w, h)} differs from {size}")
        corners, ids, _, _ = detector.detectBoard(gray)
        if corners is None or ids is None or len(ids) < min_corners:
            continue
        obj.append(board_corners[ids.reshape(-1)])
        img.append(corners.reshape(-1, 2))
        used.append(Path(p))
    if size is None:
        raise IntrinsicCalibrationError("no readable images")
    intr, rms = calibrate_from_corners(obj, img, size)
    return intr, rms, used

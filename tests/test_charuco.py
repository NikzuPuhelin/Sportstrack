import cv2
import numpy as np
import pytest

from sportstrack.calibration import (
    IntrinsicCalibrationError,
    calibrate_from_charuco,
    make_charuco_board,
)

SQUARES, SQ, MK = (7, 5), 0.04, 0.03
K_TRUE = np.array([[1000.0, 0, 640], [0, 1000.0, 480], [0, 0, 1]])
SIZE = (1280, 960)


def _render(board, rvec, tvec_center, partial=False):
    """Project a rendered ChArUco board through the true camera (planar homography)."""
    w_m, h_m = SQUARES[0] * SQ, SQUARES[1] * SQ
    px = 1200
    img = board.generateImage((px, int(px * h_m / w_m)), marginSize=0, borderBits=1)
    sx, sy = w_m / img.shape[1], h_m / img.shape[0]
    R, _ = cv2.Rodrigues(np.asarray(rvec, float))
    centre = np.array([w_m / 2, h_m / 2, 0.0])
    t = np.asarray(tvec_center, float) - R @ centre
    Hm = K_TRUE @ np.column_stack([R[:, 0], R[:, 1], t]) @ np.diag([sx, sy, 1.0])
    out = cv2.warpPerspective(img, Hm, SIZE, borderValue=255)
    if partial:  # chop a quarter of the board off: ChArUco must still cope
        out[:, : SIZE[0] // 5] = 255
    return out


@pytest.fixture(scope="module")
def images(tmp_path_factory):
    board = make_charuco_board(SQUARES, SQ, MK)
    d = tmp_path_factory.mktemp("charuco")
    rng = np.random.default_rng(3)
    paths = []
    for i in range(14):
        rvec = rng.uniform(-0.55, 0.55, 3) * [1, 1, 0.6]
        centre = [rng.uniform(-0.05, 0.05), rng.uniform(-0.04, 0.04), rng.uniform(0.55, 0.8)]
        img = _render(board, rvec, centre, partial=(i % 4 == 3))
        p = d / f"v{i}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    return paths


def test_charuco_recovers_known_intrinsics(images):
    intr, rms, used = calibrate_from_charuco(images, SQUARES, SQ, MK)
    assert len(used) >= 10
    assert rms < 1.0
    fx, fy = intr.K[0, 0], intr.K[1, 1]
    assert fx == pytest.approx(1000, rel=0.05) and fy == pytest.approx(1000, rel=0.05)
    assert intr.K[0, 2] == pytest.approx(640, abs=25) and intr.K[1, 2] == pytest.approx(480, abs=25)


def test_charuco_input_validation(tmp_path):
    with pytest.raises(IntrinsicCalibrationError, match="smaller"):
        make_charuco_board(SQUARES, 0.04, 0.05)
    with pytest.raises(IntrinsicCalibrationError, match="unknown ArUco"):
        make_charuco_board(SQUARES, SQ, MK, dictionary="DICT_NOPE")
    with pytest.raises(IntrinsicCalibrationError, match="no readable"):
        calibrate_from_charuco([tmp_path / "missing.png"], SQUARES, SQ, MK)
    blank = tmp_path / "blank.png"
    cv2.imwrite(str(blank), np.full((200, 300), 255, np.uint8))
    with pytest.raises(IntrinsicCalibrationError, match="usable views"):
        calibrate_from_charuco([blank] * 6, SQUARES, SQ, MK)

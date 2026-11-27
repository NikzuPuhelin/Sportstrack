import cv2
import numpy as np
import pytest

from sportstrack.calibration import (
    CalibrationError,
    CameraModel,
    IntrinsicCalibrationError,
    calibrate_from_corners,
    checkerboard_object_points,
    match_landmarks,
    solve_extrinsics,
)


def test_ray_passes_through_projected_point(scene):
    cam = scene.cameras["cam1"]
    X = np.array([[0.5, -0.3, 1.2], [2.0, 1.0, 0.5], [-3.0, 2.0, 1.7]])
    origin, dirs = cam.rays(cam.project(X))
    for x, d in zip(X, dirs, strict=True):
        v = x - origin
        assert np.linalg.norm(v - np.dot(v, d) * d) < 5e-3  # includes lens-distortion inversion


def test_camera_center_and_depth(scene):
    cam = scene.cameras["cam2"]
    assert np.allclose(cam.R @ cam.center + cam.t, 0, atol=1e-9)
    assert cam.depth(np.array([[0.0, 0.0, 1.0]]))[0] > 0  # look-at target is in front


def test_camera_json_roundtrip(scene, tmp_path):
    cam = scene.cameras["cam3"]
    cam.save(tmp_path / "c.json")
    back = CameraModel.load(tmp_path / "c.json", camera_id="cam3")
    for a in ("K", "dist", "R", "t"):
        assert np.allclose(getattr(cam, a), getattr(back, a))
    assert back.image_size == cam.image_size


def test_camera_file_without_extrinsics_is_rejected(scene):
    d = scene.cameras["cam1"].intrinsics.to_dict()
    with pytest.raises(ValueError, match="extrinsics"):
        CameraModel.from_dict(d)


def _landmarks(planar: bool) -> np.ndarray:
    g = np.array([(x, y, 0.0) for x in (-4, 0, 4) for y in (-3, 0, 3)])
    if planar:
        return g
    return np.vstack([g, [[2, 2, 1.0], [-2, 1, 0.9], [0, -2, 1.5]]])


@pytest.mark.parametrize("planar", [True, False])
def test_solve_extrinsics_exact_data_recovers_pose(scene, planar):
    cam = scene.cameras["cam2"]
    world = _landmarks(planar)
    est, rep = solve_extrinsics("cam2", cam.intrinsics, world, cam.project(world))
    assert rep.rmse_px < 1e-3
    assert np.linalg.norm(est.center - cam.center) < 1e-3
    assert np.allclose(est.R, cam.R, atol=1e-5)


def test_solve_extrinsics_noisy_data_has_small_reprojection_error(scene):
    cam = scene.cameras["cam4"]
    world = _landmarks(planar=False)
    rng = np.random.default_rng(1)
    uv = cam.project(world) + rng.normal(0, 0.4, (len(world), 2))
    est, rep = solve_extrinsics("cam4", cam.intrinsics, world, uv)
    assert rep.rmse_px < 1.0
    assert np.linalg.norm(est.center - cam.center) < 0.25
    assert rep.worst()[1] >= rep.rmse_px


def test_solve_extrinsics_needs_enough_points(scene):
    cam = scene.cameras["cam1"]
    world = _landmarks(True)[:5]
    with pytest.raises(CalibrationError, match="at least 6"):
        solve_extrinsics("cam1", cam.intrinsics, world, cam.project(world))


def test_match_landmarks_pairs_by_name():
    names, xyz, uv = match_landmarks(
        {"a": [0, 0, 0], "b": [1, 0, 0], "c": [2, 0, 0]}, {"c": [5, 5], "a": [1, 1], "z": [9, 9]}
    )
    assert names == ["a", "c"]
    assert xyz.tolist() == [[0, 0, 0], [2, 0, 0]]
    assert uv.tolist() == [[1, 1], [5, 5]]


def test_intrinsic_calibration_recovers_known_camera():
    size = (1280, 720)
    K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    dist = np.array([-0.08, 0.02, 0.0005, -0.0003, 0.0])
    board = checkerboard_object_points(9, 6, 0.1)
    rng = np.random.default_rng(3)
    obj, img = [], []
    for _ in range(12):
        rvec = rng.normal(0, 0.3, 3)
        tvec = np.array([-0.4, -0.25, 2.0]) + rng.uniform([-0.2, -0.1, -0.2], [0.2, 0.1, 0.6])
        pts, _ = cv2.projectPoints(board, rvec, tvec, K, dist)
        obj.append(board)
        img.append(pts)
    intr, rms = calibrate_from_corners(obj, img, size)
    assert rms < 0.05
    assert abs(intr.K[0, 0] - 900) / 900 < 0.02
    assert abs(intr.K[0, 2] - 640) < 5


def test_intrinsic_calibration_needs_views():
    board = checkerboard_object_points(9, 6, 0.1)
    with pytest.raises(IntrinsicCalibrationError):
        calibrate_from_corners([board], [board[:, :2]], (640, 480))

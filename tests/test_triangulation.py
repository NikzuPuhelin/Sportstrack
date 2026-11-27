import numpy as np

from sportstrack.fusion import triangulate_points, triangulate_two_view_cv2

RNG = np.random.default_rng(7)
X_TRUE = RNG.uniform([-3, -3, 0.2], [3, 3, 2.0], size=(25, 3))


def _observe(cams, X, noise=0.0, rng=None):
    rng = rng or np.random.default_rng(0)
    return np.stack([c.project(X) + rng.normal(0, noise, (len(X), 2)) for c in cams])


def test_exact_observations_triangulate_exactly(scene):
    cams = list(scene.cameras.values())
    res = triangulate_points(cams, _observe(cams, X_TRUE), np.ones((4, len(X_TRUE))))
    assert np.abs(res.xyz - X_TRUE).max() < 5e-3  # residual comes from undistortion tolerance
    assert (res.n_views == 4).all()


def test_matches_opencv_two_view_triangulation(scene):
    a, b = scene.cameras["cam1"], scene.cameras["cam2"]
    pa, pb = a.project(X_TRUE), b.project(X_TRUE)
    ours = triangulate_points([a, b], np.stack([pa, pb]), np.ones((2, len(X_TRUE)))).xyz
    ref = triangulate_two_view_cv2(a, b, pa, pb)
    assert np.abs(ours - ref).max() < 5e-3


def test_noise_accuracy_and_reprojection_error(scene):
    cams = list(scene.cameras.values())
    res = triangulate_points(cams, _observe(cams, X_TRUE, noise=0.7), np.ones((4, len(X_TRUE))))
    assert np.linalg.norm(res.xyz - X_TRUE, axis=1).mean() < 0.03
    assert 0.2 < np.nanmean(res.reproj_px) < 1.5


def test_more_views_reduce_error(scene):
    cams = list(scene.cameras.values())
    obs = _observe(cams, X_TRUE, noise=1.0, rng=np.random.default_rng(2))
    conf = np.ones((4, len(X_TRUE)))
    e2 = np.linalg.norm(triangulate_points(cams[:2], obs[:2], conf[:2]).xyz - X_TRUE, axis=1).mean()
    e4 = np.linalg.norm(triangulate_points(cams, obs, conf).xyz - X_TRUE, axis=1).mean()
    assert e4 < e2


def test_single_outlier_view_is_rejected(scene):
    cams = list(scene.cameras.values())
    obs = _observe(cams, X_TRUE)
    obs[2] += np.array([60.0, -40.0])  # one camera mis-associated
    res = triangulate_points(cams, obs, np.ones((4, len(X_TRUE))), outlier_px=8.0)
    assert np.abs(res.xyz - X_TRUE).max() < 0.02
    assert (res.n_views == 3).all()

    no_reject = triangulate_points(cams, obs, np.ones((4, len(X_TRUE))), outlier_px=None)
    assert np.abs(no_reject.xyz - X_TRUE).max() > 0.1  # confirms the rejection is what helped


def test_low_confidence_view_is_downweighted(scene):
    cams = list(scene.cameras.values())
    obs = _observe(cams, X_TRUE)
    obs[0] += 12.0  # bad view, but flagged with tiny confidence
    conf = np.ones((4, len(X_TRUE)))
    conf[0] = 0.01
    res = triangulate_points(cams, obs, conf, outlier_px=None)
    assert np.linalg.norm(res.xyz - X_TRUE, axis=1).mean() < 0.05


def test_too_few_views_yields_nan(scene):
    cams = list(scene.cameras.values())
    conf = np.zeros((4, 3))
    conf[0, :] = 1.0  # only one camera sees the points
    res = triangulate_points(cams, _observe(cams, X_TRUE[:3]), conf)
    assert np.isnan(res.xyz).all()
    assert (res.n_views == 0).all()


def test_nan_observations_are_ignored(scene):
    cams = list(scene.cameras.values())
    obs = _observe(cams, X_TRUE[:3])
    obs[1, 0] = np.nan
    obs[3, 0] = np.nan
    res = triangulate_points(cams, obs, np.ones((4, 3)))
    assert res.n_views.tolist() == [2, 4, 4]
    assert np.abs(res.xyz - X_TRUE[:3]).max() < 5e-3


def test_points_with_different_view_sets_are_each_solved_from_their_own_views(scene):
    cams = list(scene.cameras.values())
    obs = _observe(cams, X_TRUE)
    conf = np.ones((4, len(X_TRUE)))
    rng = np.random.default_rng(3)
    for j in range(len(X_TRUE)):  # every point loses between zero and three of its views
        for v in rng.choice(4, size=rng.integers(0, 4), replace=False):
            conf[v, j] = 0.0
    obs[conf == 0] = np.nan
    res = triangulate_points(cams, obs, conf)
    views = (conf > 0).sum(axis=0)
    solved = views >= 2
    assert (res.n_views[solved] == views[solved]).all() and (res.n_views[~solved] == 0).all()
    assert np.abs(res.xyz[solved] - X_TRUE[solved]).max() < 5e-3
    assert np.isnan(res.xyz[~solved]).all()


def test_a_point_behind_a_camera_is_not_returned(scene):
    cams = list(scene.cameras.values())
    obs = _observe(cams, X_TRUE[:3])
    obs[1] = obs[0]  # two views whose rays are parallel pixels of different cameras: garbage
    res = triangulate_points(cams[:2], obs[:2], np.ones((2, 3)))
    ok = np.isfinite(res.xyz).all(axis=1)
    for X in res.xyz[ok]:
        assert all(c.depth(X[None])[0] > 0 for c in cams[:2])

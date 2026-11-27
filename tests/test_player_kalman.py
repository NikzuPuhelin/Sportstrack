import numpy as np

from sportstrack.filtering import IMMKalman3D, PlayerKalman


def test_player_kalman_follows_a_runner():
    kf = PlayerKalman(np.array([0.0, 0.0, 1.0]))
    dt, v = 1 / 30, 6.0
    for i in range(1, 60):
        kf.predict(dt)
        kf.update(np.array([v * i * dt, 0.0, 1.0]), 0.05)
    assert abs(kf.velocity[0] - v) < 0.3
    assert np.linalg.norm(kf.position[:2] - [v * 59 * dt, 0.0]) < 0.05


def test_unseen_player_slows_down_instead_of_running_off():
    kf = PlayerKalman(np.zeros(3), np.array([8.0, 0.0, 0.0]))
    for _ in range(90):  # three seconds without a sighting
        kf.predict(1 / 30)
        kf.damp_velocity(1 / 30, 1.0)
    assert kf.velocity[0] < 0.5
    assert kf.position[0] < 8.5  # an undamped model would be 24 m away


def test_one_camera_measurement_corrects_only_across_its_line_of_sight():
    kf = PlayerKalman(np.zeros(3))
    kf.predict(0.1)
    across_before, along_before = kf.P[1, 1], kf.P[0, 0]
    cov = np.diag([2.0**2, 0.05**2, 10.0**2])  # vague in x (along the sight line), sharp in y
    kf.update(np.array([1.0, 1.0, 0.0]), cov)
    assert kf.P[1, 1] < 0.2 * across_before
    assert kf.P[0, 0] > 0.8 * along_before
    assert abs(kf.position[1] - 1.0) < 0.1 and abs(kf.position[0]) < 0.2


def test_reset_discards_the_old_state():
    kf = PlayerKalman(np.zeros(3), np.array([5.0, 0.0, 0.0]))
    kf.reset(np.array([3.0, 4.0, 1.0]))
    assert np.allclose(kf.position, [3.0, 4.0, 1.0]) and np.allclose(kf.velocity, 0.0)


def _noisy(rng, truth, sigma=0.1):
    return truth + rng.normal(0.0, sigma, 3)


def test_imm_averages_a_resting_target_harder_than_a_manoeuvre_model():
    rng = np.random.default_rng(0)
    truth = np.array([4.0, -2.0, 0.13])
    imm = IMMKalman3D(truth, [(1.0, None), (30.0, None)], meas_noise_m=0.1, p_stay=0.98)
    single = IMMKalman3D(truth, [(30.0, None)], meas_noise_m=0.1)
    e_imm, e_single = [], []
    for i in range(1, 200):
        for f in (imm, single):
            f.predict(1 / 30)
            f.update(_noisy(rng, truth))
        if i > 60:
            e_imm.append(np.linalg.norm(imm.position - truth))
            e_single.append(np.linalg.norm(single.position - truth))
    assert np.sqrt(np.mean(np.square(e_imm))) < 0.75 * np.sqrt(np.mean(np.square(e_single)))


def test_imm_switches_to_flight_and_keeps_falling_through_a_gap():
    g = np.array([0.0, 0.0, -9.81])
    imm = IMMKalman3D(np.array([0.0, 0.0, 2.0]), [(1.5, None), (30.0, None), (3.0, g)], 0.03)
    dt = 1 / 60
    pos = lambda t: np.array([9.0 * t, 0.0, 2.0 + 7.0 * t - 0.5 * 9.81 * t * t])  # noqa: E731
    for i in range(1, 45):
        imm.predict(dt)
        imm.update(pos(i * dt))
    assert imm.mu[2] > 0.5  # recognised as a projectile
    vz = imm.velocity[2]
    for _ in range(12):  # a fifth of a second with no detections
        imm.predict(dt)
    assert imm.velocity[2] < vz - 0.6 * 9.81 * 0.2


def test_imm_set_state_moves_every_model():
    imm = IMMKalman3D(np.zeros(3), [(1.0, None), (10.0, None)])
    imm.set_state(np.array([1.0, 2.0, 3.0]), np.array([0.5, 0.0, 0.0]))
    assert np.allclose(imm.position, [1, 2, 3]) and np.allclose(imm.velocity, [0.5, 0, 0])

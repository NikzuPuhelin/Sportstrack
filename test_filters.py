import numpy as np
import pytest

from sportstrack.config import FilterConfig
from sportstrack.filtering import ConstantVelocityKalman3D, EquipmentTracker3D, OneEuroFilter
from sportstrack.types import EquipmentObservation3D

DT = 1 / 30


def test_one_euro_suppresses_jitter_on_static_signal():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.0, beta=1.0)  # smoothing-oriented setting (cf. lag test below)
    raw = 1.0 + rng.normal(0, 0.03, 300)
    out = np.array([f(np.array(v), i * DT) for i, v in enumerate(raw)])
    assert out[30:].std() < 0.5 * raw[30:].std()


def test_one_euro_follows_constant_velocity_with_low_lag():
    f = OneEuroFilter(min_cutoff=1.5, beta=10.0)
    t = np.arange(90) * DT
    out = np.array([f(np.array(2.0 * ti), ti) for ti in t])
    assert np.abs(out[30:] - 2.0 * t[30:]).max() < 0.03  # < 3 cm lag at 2 m/s


def test_one_euro_without_speed_adaptation_lags_badly():
    """Regression guard for the unit pitfall: the paper's pixel-space beta is wrong for metres."""
    f = OneEuroFilter(min_cutoff=1.0, beta=0.05)
    t = np.arange(90) * DT
    out = np.array([f(np.array(2.0 * ti), ti) for ti in t])
    assert np.abs(out[30:] - 2.0 * t[30:]).max() > 0.1


def test_one_euro_handles_nan_and_resets_after_gap():
    f = OneEuroFilter(min_cutoff=1.0, beta=1.0, reset_after_s=0.5)
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    f(x, 0.0)
    y = x.copy()
    y[0, 1] = np.nan
    out = f(y, DT)
    assert np.isnan(out[0, 1]) and np.isfinite(out).sum() == 3
    # after a long gap the value is taken as-is, not averaged with stale state
    jump = f(x + 10.0, 5.0)
    assert np.allclose(jump, x + 10.0)


def test_one_euro_rejects_shape_change():
    f = OneEuroFilter()
    f(np.zeros((17, 3)), 0.0)
    with pytest.raises(ValueError):
        f(np.zeros((5, 3)), DT)


def test_kalman_estimates_velocity():
    rng = np.random.default_rng(1)
    v = np.array([3.0, -1.0, 0.5])
    kf = ConstantVelocityKalman3D(np.zeros(3))
    for i in range(1, 40):
        kf.predict(DT)
        kf.update(v * i * DT + rng.normal(0, 0.03, 3))
    assert np.linalg.norm(kf.velocity - v) < 0.3


def test_kalman_predict_bridges_short_gaps():
    v = np.array([4.0, 0.0, 0.0])
    kf = ConstantVelocityKalman3D(np.zeros(3))
    for i in range(1, 30):
        kf.predict(DT)
        kf.update(v * i * DT)
    for _ in range(4):  # 4 missed frames
        kf.predict(DT)
    assert np.linalg.norm(kf.position - v * 33 * DT) < 0.1


def _obs(x, label="sports ball", y=0.0):
    return EquipmentObservation3D(label, np.array([x, y, 1.0]), 3, 0.9, 0.5)


def test_equipment_tracker_bridges_gap_then_drops_track():
    tr = EquipmentTracker3D(FilterConfig())
    speed = 3.0
    ids, observed = [], []
    for i in range(6):
        out = tr.update([_obs(speed * i * DT)], i * DT)
        if out:
            ids.append(out[0].track_id)
            observed.append(out[0].observed)
    assert len(set(ids)) == 1 and all(observed)
    assert abs(out[0].velocity[0] - speed) < 0.8

    for i in range(6, 9):  # 3-frame dropout: coasts on the Kalman prediction
        out = tr.update([], i * DT)
        assert len(out) == 1 and not out[0].observed
        assert abs(out[0].position[0] - speed * i * DT) < 0.1

    out = tr.update([_obs(speed * 9 * DT)], 9 * DT)  # reappears: same track
    assert out[0].track_id == ids[0] and out[0].observed

    for i in range(10, 10 + FilterConfig().max_gap_frames + 1):
        out = tr.update([], i * DT)
    assert out == []  # gap longer than max_gap_frames: track dies


def test_equipment_tracker_ignores_one_frame_false_positive():
    tr = EquipmentTracker3D(FilterConfig())
    assert tr.update([_obs(0.0)], 0.0) == []  # tentative (confirm_hits=2)
    assert tr.update([], DT) == []  # missed -> tentative track dies
    assert tr.update([_obs(0.0)], 2 * DT) == []  # starts over


def test_equipment_tracker_keeps_labels_and_objects_separate():
    tr = EquipmentTracker3D(FilterConfig())
    for i in range(4):
        out = tr.update(
            [_obs(0.1 * i), _obs(5.0 + 0.1 * i, y=3.0), _obs(0.1 * i, label="tennis racket")],
            i * DT,
        )
    assert len(out) == 3 and len({e.track_id for e in out}) == 3

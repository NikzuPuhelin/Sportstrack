import numpy as np

from sportstrack.config import FilterConfig
from sportstrack.filtering import ConstantVelocityKalman3D, EquipmentTracker3D
from sportstrack.types import EquipmentObservation3D

G = 9.81


def _flight(t, z0=1.0, v=(8.0, 2.0, 6.0)):
    return np.array([v[0] * t, v[1] * t, z0 + v[2] * t - 0.5 * G * t * t])


def _coast_error(acceleration):
    dt = 1 / 60
    kf = ConstantVelocityKalman3D(_flight(0), 30.0, 0.01, acceleration=acceleration)
    for i in range(1, 25):
        kf.predict(dt)
        kf.update(_flight(i * dt))
    for _ in range(8):  # eight frames of missed detections (~133 ms)
        kf.predict(dt)
    return np.linalg.norm(kf.position - _flight(32 * dt))


def test_ballistic_model_bridges_gaps_better_than_constant_velocity():
    err_cv = _coast_error(None)
    err_ballistic = _coast_error(np.array([0.0, 0.0, -G]))
    assert err_ballistic < 0.5 * err_cv
    assert err_ballistic < 0.03


def test_zero_acceleration_matches_constant_velocity():
    a = ConstantVelocityKalman3D(np.zeros(3), acceleration=None)
    b = ConstantVelocityKalman3D(np.zeros(3), acceleration=np.zeros(3))
    for kf in (a, b):
        kf.update(np.array([1.0, 0, 0]))
        kf.predict(0.1)
    assert np.allclose(a.x, b.x)


def test_gravity_applies_only_to_configured_labels():
    tracker = EquipmentTracker3D(FilterConfig(confirm_hits=1))
    obs = lambda label: EquipmentObservationFactory(label)  # noqa: E731
    out = tracker.update([obs("sports ball"), obs("tennis racket")], 0.0)
    out = tracker.update([], 0.5)  # coast half a second with no detections
    by_label = {e.label: e for e in out}
    assert by_label["sports ball"].velocity[2] < -4.0  # accelerating downward
    assert abs(by_label["tennis racket"].velocity[2]) < 1e-9  # constant velocity


def EquipmentObservationFactory(label):
    pos = np.array([0.0, 0.0, 3.0]) if label == "sports ball" else np.array([5.0, 0.0, 1.0])
    return EquipmentObservation3D(label, pos, 3, 0.9, 0.5)


def test_gravity_can_be_disabled():
    tracker = EquipmentTracker3D(FilterConfig(confirm_hits=1, ballistic_labels=[]))
    tracker.update([EquipmentObservationFactory("sports ball")], 0.0)
    (ball,) = tracker.update([], 0.2)
    assert abs(ball.velocity[2]) < 1e-9

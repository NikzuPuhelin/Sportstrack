import numpy as np

from sportstrack.config import InteractionConfig, KinematicsConfig
from sportstrack.kinematics import (
    InteractionDetector,
    KinematicsEngine,
    compute_joint_angles,
    finite_difference,
    joint_angle_deg,
)
from sportstrack.skeleton import KP, NUM_KEYPOINTS
from sportstrack.synthetic import BASE_POSE
from sportstrack.types import EventType

from .conftest import make_equipment, make_player

DT = 1 / 30


def test_joint_angle_known_values():
    o = np.zeros(3)
    assert np.isclose(joint_angle_deg([1, 0, 0], o, [0, 1, 0]), 90)
    assert np.isclose(joint_angle_deg([1, 0, 0], o, [-1, 0, 0]), 180)
    assert np.isclose(joint_angle_deg([1, 0, 0], o, [1, 1, 0]), 45)
    assert np.isnan(joint_angle_deg(o, o, [1, 0, 0]))  # degenerate
    assert np.isnan(joint_angle_deg([np.nan, 0, 0], o, [1, 0, 0]))


def test_standing_pose_has_straight_knees_and_elbows():
    angles = compute_joint_angles(BASE_POSE)
    assert set(angles) == {
        f"{s}_{j}" for s in ("left", "right") for j in ("elbow", "shoulder", "hip", "knee")
    }
    assert angles["left_knee"] > 178 and angles["right_knee"] > 178
    assert angles["left_elbow"] > 170


def _arm_player(phi_deg: float):
    """Elbow angle = 180 - phi."""
    kp = np.full((NUM_KEYPOINTS, 3), np.nan)
    kp[KP["left_shoulder"]] = [0, 0, 0]
    kp[KP["left_elbow"]] = [1, 0, 0]
    phi = np.radians(phi_deg)
    kp[KP["left_wrist"]] = [1 + np.cos(phi), np.sin(phi), 0]
    return make_player(1, kp)


def test_angular_velocity_in_degrees_per_second():
    eng = KinematicsEngine()
    omega = 90.0  # deg/s -> 3 deg per frame
    for i in range(3):
        p = _arm_player(omega * i * DT)
        eng.update(p, i * DT)
    assert np.isclose(p.joint_angles_deg["left_elbow"], 180 - omega * 2 * DT)
    assert np.isclose(p.joint_angular_velocity_dps["left_elbow"], -omega)
    assert np.isnan(p.joint_angular_velocity_dps["right_knee"])  # undefined joint stays NaN


def test_linear_velocity_in_metres_per_second_and_gap_guard():
    eng = KinematicsEngine(KinematicsConfig(max_gap_s=0.25))
    speed = 2.0

    def at(t):
        kp = np.tile([speed * t, 0.0, 1.0], (NUM_KEYPOINTS, 1))
        return make_player(1, kp)

    p0 = at(0.0)
    eng.update(p0, 0.0)
    assert np.isnan(p0.keypoint_velocity_mps).all()  # no history yet
    assert np.isnan(p0.root_speed_mps)

    p1 = at(DT)
    eng.update(p1, DT)
    assert np.allclose(p1.keypoint_velocity_mps, [speed, 0, 0])
    assert np.isclose(p1.root_speed_mps, speed)

    p2 = at(1.0)  # gap far beyond max_gap_s: no derivative across it
    eng.update(p2, 1.0)
    assert np.isnan(p2.keypoint_velocity_mps).all()


def test_finite_difference_handles_uneven_timestamps():
    t = np.array([0.0, 0.1, 0.25, 0.4, 0.8])
    x = np.stack([3.0 * t, -2.0 * t], axis=1)
    assert np.allclose(finite_difference(x, t), [[3.0, -2.0]] * len(t))


# ------------------------------------------------------------------------- interactions


def _player_with_wrist(at):
    kp = np.full((NUM_KEYPOINTS, 3), np.nan)
    kp[KP["right_wrist"]] = at
    return make_player(7, kp)


def test_possession_start_then_release_with_speed():
    det = InteractionDetector(InteractionConfig())
    player = _player_with_wrist([0.0, 0.0, 1.0])
    events = []
    for i in range(3):  # ball within 0.3 m for 3 frames
        events += det.update([player], [make_equipment([0.2, 0, 1.0])], i, i * DT)
    assert [e.type for e in events] == [EventType.POSSESSION_START]
    assert events[0].player_id == 7 and events[0].keypoint == "right_wrist"

    # Ball is next seen 1.2 m away (beyond radius * hysteresis = 0.45 m, and beyond the 1.0 m
    # strike radius so this isolates the release) and moving fast.
    out = det.update([player], [make_equipment([1.2, 0, 1.0], vel=[8, 0, 0])], 3, 3 * DT)
    assert [e.type for e in out] == [EventType.POSSESSION_END, EventType.RELEASE]
    assert out[1].equipment_speed_mps == 8


def test_hard_kick_fires_both_release_and_strike():
    """Documented behaviour: an impulsive departure right next to the foot is both events."""
    det = InteractionDetector(InteractionConfig())
    player = _player_with_wrist([0.0, 0.0, 1.0])
    for i in range(3):
        det.update([player], [make_equipment([0.1, 0, 1.0])], i, i * DT)
    out = det.update([player], [make_equipment([0.7, 0, 1.0], vel=[8, 0, 0])], 3, 3 * DT)
    assert [e.type for e in out] == [EventType.POSSESSION_END, EventType.RELEASE, EventType.STRIKE]


def test_slow_departure_is_not_a_release():
    det = InteractionDetector()
    player = _player_with_wrist([0.0, 0.0, 1.0])
    for i in range(3):
        det.update([player], [make_equipment([0.1, 0, 1.0])], i, i * DT)
    out = det.update([player], [make_equipment([0.8, 0, 1.0], vel=[0.5, 0, 0])], 3, 3 * DT)
    assert [e.type for e in out] == [EventType.POSSESSION_END]


def test_brief_proximity_is_not_possession():
    det = InteractionDetector(InteractionConfig(possession_min_frames=3))
    player = _player_with_wrist([0.0, 0.0, 1.0])
    ev = []
    for i, x in enumerate([0.2, 0.2, 2.0, 0.2, 0.2]):  # never 3 consecutive frames
        ev += det.update([player], [make_equipment([x, 0, 1.0])], i, i * DT)
    assert ev == []


def test_strike_detected_once_with_cooldown():
    det = InteractionDetector(InteractionConfig())
    player = _player_with_wrist([0.0, 0.0, 1.0])
    events = []
    velocities = [[0, 0, 0], [0, 0, 0], [12, 0, 0], [12, 0, 0], [12, 0, 0]]
    for i, v in enumerate(velocities):
        events += det.update([player], [make_equipment([0.8, 0, 1.0], vel=v)], i, i * DT)
    strikes = [e for e in events if e.type == EventType.STRIKE]
    assert len(strikes) == 1
    assert strikes[0].player_id == 7 and strikes[0].frame_index == 2


def test_fast_ball_far_from_everyone_is_not_a_strike():
    det = InteractionDetector()
    player = _player_with_wrist([0.0, 0.0, 1.0])
    events = []
    for i, v in enumerate([[0, 0, 0], [0, 0, 0], [15, 0, 0]]):
        events += det.update([player], [make_equipment([5.0, 0, 1.0], vel=v)], i, i * DT)
    assert events == []

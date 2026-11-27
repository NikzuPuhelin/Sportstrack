import numpy as np
import pytest

from sportstrack.config import FilterConfig, FusionConfig
from sportstrack.filtering import EquipmentTracker3D
from sportstrack.fusion import EquipmentFuser
from sportstrack.skeleton import NUM_KEYPOINTS
from sportstrack.types import EquipmentObservation3D, Player3D

DT = 1 / 30


def player(pid: int, xy, vel=(0.0, 0.0, 0.0)) -> Player3D:
    return Player3D(
        global_id=pid,
        keypoints=np.full((NUM_KEYPOINTS, 3), np.nan),
        confidence=np.ones(NUM_KEYPOINTS),
        n_views=np.full(NUM_KEYPOINTS, 4),
        reproj_error_px=np.zeros(NUM_KEYPOINTS),
        root_filtered=np.array([xy[0], xy[1], 0.95]),
        root_velocity_mps=np.array(vel, float),
    )


def ball(pos) -> EquipmentObservation3D:
    return EquipmentObservation3D("sports ball", np.array(pos, float), 3, 0.9, 0.5)


def run_with_runner(tracker, frames, speed=3.0, offset=(0.2, 0.1, 0.0), start=0):
    """A ball tucked in the arms of player 7, who runs along +x."""
    out = []
    for i in range(start, start + frames):
        t = i * DT
        runner = player(7, (speed * t, 0.0), (speed, 0.0, 0.0))
        pos = [speed * t + offset[0], offset[1], 0.95 + offset[2]]
        out = tracker.update([ball(pos)], t, [runner])
    return out


def test_ball_that_vanishes_in_a_players_arms_keeps_its_id_and_follows_them():
    tracker = EquipmentTracker3D(FilterConfig())
    (b,) = run_with_runner(tracker, 40)
    first_id = b.track_id
    for i in range(40, 100):  # two seconds buried in a tackle: nothing detected
        t = i * DT
        out = tracker.update([], t, [player(7, (3.0 * t, 0.0), (3.0, 0, 0))])
    (b,) = out
    assert b.track_id == first_id and not b.observed and b.held_by == 7
    assert np.linalg.norm(b.position[:2] - [3.0 * 99 * DT + 0.2, 0.1]) < 0.15
    # it re-appears a bit off the player: same ID again
    t = 100 * DT
    (b,) = tracker.update([ball([3.0 * t + 0.9, 0.3, 0.3])], t, [player(7, (3.0 * t, 0.0))])
    assert b.track_id == first_id and b.observed and b.held_by is None


def test_a_thrown_ball_is_not_bound_to_the_passer():
    tracker = EquipmentTracker3D(FilterConfig())
    for i in range(30):  # flies away from the quarterback at 15 m/s
        t = i * DT
        tracker.update(
            [ball([15.0 * t, 0.0, 2.0 + 6.0 * t - 4.9 * t * t])], t, [player(1, (0.0, 0.0))]
        )
    for i in range(30, 60):
        out = tracker.update([], i * DT, [player(1, (0.0, 0.0))])
    assert out == []  # lost for good after the short ballistic gap, not "held by 1"


def test_a_resting_ball_survives_a_long_detection_gap_but_not_forever():
    tracker = EquipmentTracker3D(FilterConfig())
    for i in range(45):
        t = i * DT
        out = tracker.update([ball([5.0, -20.0, 0.13])], t, [])
    (b,) = out
    tid = b.track_id
    t = 45 * DT
    for i in range(45, 45 + 60):  # two seconds unseen (far away, edge-on, in shadow)
        out = tracker.update([], i * DT, [])
    assert [e.track_id for e in out] == [tid] and not out[0].observed
    t = 105 * DT
    (b,) = tracker.update([ball([5.1, -20.05, 0.13])], t, [])
    assert b.track_id == tid
    for i in range(106, 106 + 130):  # then 4+ seconds of nothing
        out = tracker.update([], i * DT, [])
    assert out == []


def test_a_moving_ball_is_still_dropped_after_the_short_gap():
    tracker = EquipmentTracker3D(FilterConfig())
    for i in range(20):
        t = i * DT
        tracker.update([ball([6.0 * t, 0.0, 1.0])], t, [])
    for i in range(20, 40):
        out = tracker.update([], i * DT, [])
    assert out == []


def two_cameras():
    from sportstrack.calibration import CameraModel, Intrinsics, look_at

    cams = {}
    for name, pos in (("a", (-25.0, 0.0, 8.0)), ("b", (0.0, -25.0, 8.0))):
        K = np.array([[1100.0, 0.0, 640.0], [0.0, 1100.0, 360.0], [0.0, 0.0, 1.0]])
        R, t = look_at(np.array(pos), np.array([0.0, 0.0, 1.0]))
        cams[name] = CameraModel.from_intrinsics(
            name, Intrinsics((1280, 720), K, np.zeros(5)), R, t
        )
    return cams


def test_observation_covariance_is_looser_along_the_line_of_sight():
    cams = two_cameras()
    fuser = EquipmentFuser(FusionConfig(), cams)
    point = np.array([0.0, 0.0, 1.0])
    cov = fuser.covariance(["a"], point, 2.0)  # one camera: depth is (almost) unknown
    along = (point - cams["a"].center) / np.linalg.norm(point - cams["a"].center)
    across = np.cross(along, [0.0, 0.0, 1.0])
    across /= np.linalg.norm(across)
    assert along @ cov @ along > 100 * (across @ cov @ across)
    both = fuser.covariance(["a", "b"], point, 2.0)  # two cameras pin it down in every direction
    assert np.trace(both) < 0.05 * np.trace(cov)
    assert np.all(np.linalg.eigvalsh(both) > 0)


def test_a_throw_that_outruns_the_gate_keeps_the_balls_id():
    """At 10 fps a ball thrown at 20 m/s moves 2 m between frames - further than the base gate.  It
    must not be reborn under a new ID while the old track sits frozen in the passer's hands."""
    tracker = EquipmentTracker3D(FilterConfig())
    qb = player(1, (0.0, 0.0))
    first_id = None
    for i in range(10):  # a second in the quarterback's hands
        out = tracker.update([ball([0.2, 0.1, 1.2])], i * 0.1, [qb])
        first_id = out[0].track_id if out else first_id
    seen = []
    for k in range(1, 8):  # released: 2 m per frame
        out = tracker.update([ball([0.2 + 2.0 * k, 0.1, 1.2])], 0.9 + 0.1 * k, [qb])
        seen.append([(e.track_id, e.observed) for e in out])
    assert all(len(frame) <= 2 for frame in seen)  # at most the old and a tentative new one ...
    assert seen[-1] == [(first_id, True)]  # ... which are one ball again: a single, observed track
    assert out[0].position[0] == pytest.approx(0.2 + 2.0 * 7, abs=0.5)


def test_a_new_ball_far_from_a_lost_one_is_a_different_ball():
    tracker = EquipmentTracker3D(FilterConfig())
    for i in range(12):
        tracker.update([ball([5.0, 0.0, 0.13])], i * 0.1, [])
    ids = set()
    for k in range(6):  # the first ball stops being seen; a second one appears across the field
        out = tracker.update([ball([30.0 + 0.1 * k, 12.0, 0.13])], 1.2 + 0.1 * k, [])
        ids.update(e.track_id for e in out)
    assert len(ids) == 2  # the old one is still held as resting, the new one has its own ID

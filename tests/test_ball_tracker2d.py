"""The image-space ball tracker: link sparse, noisy detections into one believable ball."""

import numpy as np
import pytest

from sportstrack.filtering import BallTracker2D, BallTrackerConfig
from sportstrack.skeleton import NUM_KEYPOINTS
from sportstrack.types import EquipmentDetection2D, PersonDetection2D

DT = 1 / 30


def det(x, y, score=0.6, size=10.0):
    h = size / 2
    return EquipmentDetection2D("cam", "sports ball", np.array([x - h, y - h, x + h, y + h]), score)


def run(tracker, frames, start=0):
    """``frames`` = per-frame detection lists; returns the tracker output of every frame."""
    return [tracker.update(dets, (start + i) * DT) for i, dets in enumerate(frames)]


def primary(balls):
    return next((b for b in balls if b.primary), None)


def flight(n, x0=100.0, y0=300.0, vx=20.0, vy=-6.0):
    """A ball crossing the picture at 600 px/s (20 px per frame)."""
    return [[det(x0 + vx * i, y0 + vy * i)] for i in range(n)]


def test_a_ball_is_reported_once_it_has_been_seen_three_times():
    out = run(BallTracker2D(), flight(8))
    assert [len(o) for o in out[:2]] == [0, 0]  # not yet believed
    assert all(len(o) == 1 for o in out[2:])
    ball = primary(out[2])
    assert ball is not None and ball.observed and ball.hits == 3
    assert np.allclose(ball.center, [140.0, 288.0], atol=6.0)


def test_velocity_is_estimated_in_pixels_per_second():
    out = run(BallTracker2D(), flight(10))
    v = primary(out[-1]).velocity
    assert v[0] == pytest.approx(600.0, rel=0.25)
    assert v[1] == pytest.approx(-180.0, rel=0.35)


def test_a_short_gap_is_bridged_with_a_predicted_position_and_the_same_track():
    frames = flight(14)
    for i in (7, 8, 9):  # three frames without a sighting
        frames[i] = []
    out = run(BallTracker2D(), frames)
    ids = {b.track_id for o in out for b in o}
    assert len(ids) == 1  # one ball throughout
    gap = [primary(out[i]) for i in (7, 8, 9)]
    assert all(b is not None and not b.observed and b.score == 0.0 for b in gap)
    assert gap[2].center[0] == pytest.approx(100.0 + 20.0 * 9, abs=20.0)  # carried on by the model
    assert primary(out[10]).observed  # and picked up again


def test_a_ball_lost_for_too_long_is_forgotten_and_a_new_track_starts():
    cfg = BallTrackerConfig(max_gap_s=0.3)
    frames = flight(6) + [[] for _ in range(14)] + flight(5, x0=500.0, y0=200.0)
    out = run(BallTracker2D(cfg), frames)
    assert primary(out[6]) is not None and not primary(out[6]).observed
    assert all(not o for o in out[17:20])  # gone after 0.3 s
    first_id = primary(out[5]).track_id
    last = primary(out[-1])
    assert last is not None and last.track_id != first_id


def test_a_single_stray_detection_never_becomes_a_ball():
    frames = [[] for _ in range(10)]
    frames[4] = [det(300, 100, score=0.9)]
    assert all(not o for o in run(BallTracker2D(), frames))


def test_a_detection_that_jumps_across_the_picture_is_not_the_same_ball():
    frames = flight(8)
    frames[8 - 1] = [det(780.0, 40.0)]  # nothing flies 700 px in one frame
    out = run(BallTracker2D(), frames)
    ids = {b.track_id for o in out for b in o}
    # the real ball goes on as itself (bridged), the stray point is not adopted
    assert len(ids) == 1
    assert all(b.center[0] < 300 for o in out for b in o)


def test_the_more_convincing_ball_is_the_primary_one():
    strong = flight(10)
    weak = [[det(60.0, 60.0 + 2 * i, score=0.1)] for i in range(10)]  # nearly still, low score
    out = run(
        BallTracker2D(BallTrackerConfig(min_score=0.05)),
        [a + b for a, b in zip(strong, weak, strict=True)],
    )
    last = out[-1]
    assert len(last) == 2
    assert primary(last).center[0] > 200  # the flying one
    assert sum(b.primary for b in last) == 1


def test_boxes_that_cannot_be_a_ball_are_ignored():
    long_thin = EquipmentDetection2D("cam", "sports ball", np.array([0.0, 0.0, 80.0, 12.0]), 0.9)
    huge = det(200, 200, size=120.0)
    tiny = det(50, 50, size=1.0)
    frames = [[long_thin, huge, tiny] for _ in range(8)]
    assert all(not o for o in run(BallTracker2D(), frames))


def test_detections_below_the_score_floor_are_ignored():
    frames = [[det(100 + 20 * i, 100, score=0.02)] for i in range(8)]
    assert all(not o for o in run(BallTracker2D(BallTrackerConfig(min_score=0.05)), frames))


def test_reset_forgets_every_track_but_ids_are_not_reused():
    tracker = BallTracker2D()
    run(tracker, flight(6))
    before = primary(tracker.update([det(220.0, 270.0)], 6 * DT)).track_id
    tracker.reset()
    assert tracker.update([], 7 * DT) == []
    out = run(tracker, flight(5), start=8)
    assert primary(out[-1]).track_id != before


def test_two_balls_in_one_frame_keep_their_own_tracks():
    a = flight(10, x0=50, y0=100, vx=15, vy=0)
    b = flight(10, x0=400, y0=300, vx=-15, vy=0)
    out = run(BallTracker2D(), [x + y for x, y in zip(a, b, strict=True)])
    last = out[-1]
    assert len(last) == 2 and len({t.track_id for t in last}) == 2
    xs = sorted(t.center[0] for t in last)
    assert xs[0] == pytest.approx(50 + 15 * 9, abs=10) and xs[1] == pytest.approx(
        400 - 15 * 9, abs=10
    )


def test_config_is_serialisable_for_the_parameter_record():
    d = BallTrackerConfig(gate_px=30.0).to_dict()
    assert d["gate_px"] == 30.0 and d["confirm_hits"] == 3
    assert all(isinstance(v, (int, float)) for v in d.values())


def person(cx, cy, height=200.0, keypoints=True):
    """A standing person centred on (cx, cy) with all keypoints on a vertical line."""
    kp = np.zeros((NUM_KEYPOINTS, 3))
    if keypoints:
        kp[:, 0] = cx
        kp[:, 1] = np.linspace(cy - height / 2, cy + height / 2, NUM_KEYPOINTS)
        kp[:, 2] = 0.9
    box = np.array([cx - height / 6, cy - height / 2, cx + height / 6, cy + height / 2])
    return PersonDetection2D("cam", 1, box, 0.9, kp)


def run_with_people(tracker, frames, people_per_frame, start=0):
    return [
        tracker.update(d, (start + i) * DT, p)
        for i, (d, p) in enumerate(zip(frames, people_per_frame, strict=True))
    ]


def test_a_sighting_on_a_hand_or_head_is_not_reported_as_a_ball():
    # the same detections, once with a person standing on them and once on an empty field
    frames = flight(10, x0=300.0, y0=200.0, vx=0.0, vy=0.0)
    body = [[person(300.0, 200.0)] for _ in frames]
    assert all(not o for o in run_with_people(BallTracker2D(), frames, body))
    free = [[] for _ in frames]
    assert any(o for o in run_with_people(BallTracker2D(), frames, free))


def test_a_ball_flying_past_players_is_kept_and_beats_a_glove_for_primary():
    flying = flight(14, x0=40.0, y0=60.0, vx=18.0, vy=0.0)
    glove = [[det(600.0, 300.0, score=0.9)] for _ in range(14)]  # strong, but on a body
    people = [[person(600.0, 300.0)] for _ in range(14)]
    out = run_with_people(
        BallTracker2D(), [a + b for a, b in zip(flying, glove, strict=True)], people
    )
    last = out[-1]
    assert len(last) == 1 and primary(last).center[0] > 200  # only the free ball is reported


def test_a_person_without_keypoints_still_counts_by_their_box():
    frames = flight(8, x0=300.0, y0=200.0, vx=0.0, vy=0.0)
    people = [[person(300.0, 200.0, keypoints=False)] for _ in frames]
    assert all(not o for o in run_with_people(BallTracker2D(), frames, people))


def test_the_body_test_can_be_switched_off():
    cfg = BallTrackerConfig(body_kp_dist=0.0)
    frames = flight(8, x0=300.0, y0=200.0, vx=0.0, vy=0.0)
    people = [[person(300.0, 200.0)] for _ in frames]
    assert run_with_people(BallTracker2D(cfg), frames, people)[-1]


def test_two_boxes_on_one_blob_are_one_object():
    frames = [
        [det(100 + 15 * i, 100), det(103 + 15 * i, 101, score=0.3, size=16.0)] for i in range(8)
    ]
    out = run(BallTracker2D(), frames)
    assert {b.track_id for o in out for b in o} == {1}


def test_a_ball_seen_only_a_few_times_is_not_extrapolated_for_long():
    out = run(BallTracker2D(), flight(3) + [[] for _ in range(6)])
    assert primary(out[3]) is not None and primary(out[4]) is not None  # a short bridge...
    assert all(not o for o in out[6:])  # ...but not half a second of guessing


def test_a_track_that_leaves_the_picture_is_dropped():
    # sightings up to x = 710, then 30 px per frame: the sixth unseen frame is at x = 890, outside
    frames = flight(8, x0=500.0, y0=200.0, vx=30.0, vy=0.0) + [[] for _ in range(6)]
    inside = run(BallTracker2D(image_size=(854, 480)), frames)
    anywhere = run(BallTracker2D(), frames)
    assert inside[12] and anywhere[12]  # still in the picture (x = 860): both guess on
    assert not inside[13] and anywhere[13]  # outside: one stops at the edge, the other goes on


def test_the_primary_ball_is_not_swapped_on_every_slight_change_of_score():
    a = flight(14, x0=50.0, y0=100.0, vx=12.0, vy=0.0)
    b = flight(14, x0=50.0, y0=300.0, vx=12.0, vy=0.0)
    frames = [
        [
            det(x.center[0], x.center[1], score=0.50 + (0.06 if i % 2 else 0.0)),
            det(y.center[0], y.center[1], score=0.52),
        ]
        for i, (x, y) in enumerate(zip((d[0] for d in a), (d[0] for d in b), strict=True))
    ]
    out = run(BallTracker2D(), frames)
    ids = [primary(o).track_id for o in out[3:]]
    assert len(set(ids)) == 1


def test_a_close_up_football_is_not_rejected_for_being_big():
    frames = [[det(100 + 12 * i, 200, size=75.0)] for i in range(8)]
    assert run(BallTracker2D(), frames)[-1]

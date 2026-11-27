import numpy as np
import pytest

from sportstrack.ingest.subframe import SubFrameCorrector
from sportstrack.skeleton import NUM_KEYPOINTS
from sportstrack.types import CameraFrame, EquipmentDetection2D, PersonDetection2D


def _frame(src, residual, cam="c"):
    return CameraFrame(cam, src, src / 30, np.zeros((4, 4, 3), np.uint8), src, residual)


def _person(x, tid=1, conf=0.9):
    kp = np.zeros((NUM_KEYPOINTS, 3))
    kp[:, 0], kp[:, 1], kp[:, 2] = x, 50.0, conf
    return PersonDetection2D("c", tid, np.array([x - 5, 40, x + 5, 60.0]), 0.9, kp)


def test_interpolates_back_toward_previous_frame():
    c = SubFrameCorrector()
    c.correct_people(_frame(10, 0.0), [_person(10.0)])
    cur = _person(20.0)
    (out,) = c.correct_people(_frame(11, -0.5), [cur])  # ideal instant is half a frame earlier
    assert np.allclose(out.keypoints[:, 0], 15.0)
    assert np.allclose(out.bbox_xyxy, [10, 40, 20, 60])
    assert np.allclose(cur.keypoints[:, 0], 20.0), "input detection must not be mutated"
    assert np.allclose(out.keypoints[:, 2], 0.9)


def test_extrapolates_forward_and_clamps():
    c = SubFrameCorrector(max_alpha=1.5)
    c.correct_people(_frame(10, 0.0), [_person(10.0)])
    (out,) = c.correct_people(_frame(11, 0.5), [_person(20.0)])
    assert np.allclose(out.keypoints[:, 0], 25.0)
    c2 = SubFrameCorrector(max_alpha=1.2)
    c2.correct_people(_frame(10, 0.0), [_person(10.0)])
    (out,) = c2.correct_people(_frame(11, 0.5), [_person(20.0)])
    assert np.allclose(out.keypoints[:, 0], 22.0)  # alpha clamped to 1.2


def test_no_history_untracked_or_zero_residual_pass_through():
    c = SubFrameCorrector()
    first = _person(10.0)
    assert c.correct_people(_frame(10, 0.4), [first])[0] is first  # no previous frame yet
    assert c.correct_people(_frame(11, 0.0), [_person(20.0)])[0].keypoints[0, 0] == 20.0
    untracked = _person(30.0, tid=-1)
    assert c.correct_people(_frame(12, -0.4), [untracked])[0] is untracked


def test_repeated_source_frame_keeps_distinct_previous_sample():
    """A 30 fps camera on a 60 fps timeline serves the same source frame twice."""
    c = SubFrameCorrector()
    c.correct_people(_frame(10, 0.0), [_person(10.0)])
    (a,) = c.correct_people(_frame(11, -0.5), [_person(20.0)])
    (b,) = c.correct_people(_frame(11, 0.0), [_person(20.0)])
    assert a.keypoints[0, 0] == pytest.approx(15.0) and b.keypoints[0, 0] == 20.0


def test_missing_keypoints_are_left_alone():
    c = SubFrameCorrector()
    prev = _person(10.0)
    prev.keypoints[3, 2] = 0.0  # keypoint 3 unseen in the previous frame
    c.correct_people(_frame(10, 0.0), [prev])
    (out,) = c.correct_people(_frame(11, -0.5), [_person(20.0)])
    assert out.keypoints[3, 0] == 20.0 and out.keypoints[4, 0] == pytest.approx(15.0)


def test_lost_track_history_is_dropped():
    c = SubFrameCorrector()
    c.correct_people(_frame(10, 0.0), [_person(10.0, tid=1)])
    c.correct_people(_frame(11, 0.0), [])  # track 1 vanishes
    (out,) = c.correct_people(_frame(12, -0.5), [_person(30.0, tid=1)])
    assert out.keypoints[0, 0] == 30.0


def test_equipment_unique_label_interpolated_ambiguous_skipped():
    def ball(x):
        return EquipmentDetection2D("c", "sports ball", np.array([x - 2, 10, x + 2, 14.0]), 0.8)

    c = SubFrameCorrector()
    c.correct_equipment(_frame(10, 0.0), [ball(100.0)])
    (out,) = c.correct_equipment(_frame(11, -0.5), [ball(120.0)])
    assert out.center[0] == pytest.approx(110.0)

    c = SubFrameCorrector()
    c.correct_equipment(_frame(10, 0.0), [ball(100.0), ball(300.0)])
    two = [ball(120.0), ball(320.0)]
    assert c.correct_equipment(_frame(11, -0.5), two) == two


def test_invalid_alpha():
    with pytest.raises(ValueError):
        SubFrameCorrector(max_alpha=0.5)


def test_detection_sharing_no_confident_keypoint_with_its_history_does_not_crash():
    """After a local-ID reuse or a heavy occlusion the previous sample can have nothing in common
    with the current one: the box is then left where it is."""
    c = SubFrameCorrector()
    old = _person(10.0)
    old.keypoints[:, 2] = 0.9
    old.keypoints[:8, 2] = 0.0  # only the lower body was seen ...
    c.correct_people(_frame(10, 0.0), [old])
    new = _person(20.0)
    new.keypoints[8:, 2] = 0.0  # ... and now only the upper body
    (out,) = c.correct_people(_frame(11, -0.5), [new])
    assert np.allclose(out.bbox_xyxy, new.bbox_xyxy)

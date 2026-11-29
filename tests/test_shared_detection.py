"""One detection model for many cameras: batching, per-camera trackers, isolation of failures."""

import sys
import threading
import types
from typing import ClassVar

import numpy as np
import pytest

from sportstrack.config import Config, EquipmentConfig, PoseConfig
from sportstrack.detection import (
    EquipmentGroup,
    EquipmentView,
    GroupUnsupportedError,
    PoseGroup,
    PoseView,
    assemble_people,
)
from sportstrack.detection.shared import forget_models, shared_model
from sportstrack.fanout import CameraFailureError
from sportstrack.live import Live2DPipeline, OutputHub
from sportstrack.skeleton import NUM_KEYPOINTS
from sportstrack.types import CameraFrame, SyncedFrameSet


class Arr:
    """Stands in for a torch tensor / numpy array: ``.cpu().numpy()`` give back the data."""

    def __init__(self, a):
        self.a = np.asarray(a, dtype=float)

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy, self.conf, self.cls = Arr(xyxy), Arr(conf), Arr(cls)
        self.id = None

    def cpu(self):
        return self

    def numpy(self):
        return self


class FakeKeypoints:
    def __init__(self, n):
        xy = np.zeros((n, NUM_KEYPOINTS, 2))
        xy[:] = np.linspace(10, 50, NUM_KEYPOINTS)[None, :, None]
        self.xy = Arr(xy)
        conf = np.full((n, NUM_KEYPOINTS), 0.9)
        conf[:, 0] = 0.2  # one keypoint below the confidence floor
        self.conf = Arr(conf)


class FakeResult:
    def __init__(self, n, names=None):
        xyxy = [[10.0 * (i + 1), 10, 10.0 * (i + 1) + 20, 90] for i in range(n)]
        self.boxes = FakeBoxes(xyxy, [0.9] * n, [0] * n)
        self.keypoints = FakeKeypoints(n)


class FakeModel:
    """``predict(list_of_images)`` -> one result per image: as many people as the picture's value."""

    names: ClassVar[dict[int, str]] = {0: "person", 32: "sports ball"}

    def __init__(self, fail_on=()):
        self.calls: list[int] = []  # batch size of every call
        self.fail_on = set(fail_on)
        self.threads: set[int] = set()

    def predict(self, images, **kw):
        self.calls.append(len(images))
        self.threads.add(threading.get_ident())
        out = []
        for img in images:
            v = int(img[0, 0, 0])
            if v in self.fail_on:
                raise RuntimeError("corrupt frame")
            out.append(FakeResult(v))
        return out


class FakeTracker:
    """Gives each person an ID in order of first sight - per tracker, like BoT-SORT per camera."""

    def __init__(self):
        self.next, self.resets = 1, 0
        self.known: dict[int, int] = {}

    def update(self, det, img, feats=None):
        rows = []
        for i, box in enumerate(det.xyxy.a):
            key = round(box[0])
            if key not in self.known:
                self.known[key] = self.next
                self.next += 1
            rows.append([*box, self.known[key], 0.9, 0, i])
        return np.array(rows) if rows else np.zeros((0, 8))

    def reset(self):
        self.known, self.next = {}, 1
        self.resets += 1


def frame(cid, people, index=0):
    return CameraFrame(cid, index, 0.0, np.full((8, 8, 3), people, np.uint8))


def group(model=None, **kw):
    return PoseGroup(
        PoseConfig(device="cpu"), model=model or FakeModel(), tracker_factory=FakeTracker, **kw
    )


# ------------------------------------------------------------------------------- people


def test_cameras_of_one_frame_set_share_one_batched_inference():
    model = FakeModel()
    g = group(model)
    out = g.track_many({"a": frame("a", 2), "b": frame("b", 1), "c": frame("c", 3)})
    assert model.calls == [3]  # one forward pass for three cameras
    assert [len(out[c]) for c in "abc"] == [2, 1, 3]
    assert out["a"][0].camera_id == "a" and out["a"][0].score == pytest.approx(0.9)


def test_every_camera_has_its_own_tracker_and_therefore_its_own_ids():
    g = group()
    out = g.track_many({"a": frame("a", 2), "b": frame("b", 2)})
    assert [p.local_track_id for p in out["a"]] == [1, 2]
    assert [p.local_track_id for p in out["b"]] == [1, 2]  # not 3, 4: nothing is shared
    again = g.track_many({"a": frame("a", 2), "b": frame("b", 3)})
    assert [p.local_track_id for p in again["a"]] == [1, 2]  # a person keeps the ID
    assert [p.local_track_id for p in again["b"]] == [1, 2, 3]  # a newcomer gets the next one


def test_one_camera_can_be_reset_without_touching_the_others():
    g = group()
    g.track_many({"a": frame("a", 3), "b": frame("b", 3)})
    g.reset("a")
    out = g.track_many({"a": frame("a", 1), "b": frame("b", 1)})
    assert out["a"][0].local_track_id == 1 and out["b"][0].local_track_id == 1  # a restarted ...
    out = g.track_many({"a": frame("a", 3), "b": frame("b", 3)})
    assert [p.local_track_id for p in out["b"]] == [1, 2, 3]  # ... b kept all three
    g.reset("nobody")  # unknown camera: nothing to do


def test_a_camera_that_leaves_is_forgotten_and_comes_back_fresh():
    g = group()
    g.track_many({"a": frame("a", 3)})
    assert g.cameras == ["a"]
    g.forget("a")
    assert g.cameras == []
    assert g.track_many({"a": frame("a", 1)})["a"][0].local_track_id == 1


def test_a_batch_that_fails_is_retried_camera_by_camera_so_only_the_bad_one_is_lost():
    model = FakeModel(fail_on={7})
    g = group(model)
    out = g.track_many({"good": frame("good", 2), "bad": frame("bad", 7), "fine": frame("fine", 1)})
    assert [len(out[c]) for c in ("good", "bad", "fine")] == [2, 0, 1]
    assert g.failures["bad"] == 1 and g.failures["good"] == 0
    g.track_many({"bad": frame("bad", 7)})
    assert g.failures["bad"] == 2  # counted in a row
    g.track_many({"bad": frame("bad", 1)})
    assert g.failures["bad"] == 0  # and cleared by a good frame


def test_a_single_camera_view_works_like_any_pose_tracker():
    g = group()
    view = PoseView(g, "cam")
    people = view.track(frame("cam", 2))
    assert [p.local_track_id for p in people] == [1, 2] and people[0].camera_id == "cam"
    view.reset()
    assert view.track(frame("cam", 1))[0].local_track_id == 1


def test_keypoints_below_the_floor_are_purged_and_the_tracker_box_is_used():
    res = FakeResult(1)
    rows = np.array([[11.0, 12.0, 31.0, 92.0, 5.0, 0.8, 0.0, 0.0]])
    (p,) = assemble_people(res, rows, "c", keypoint_conf_min=0.5)
    assert p.local_track_id == 5 and p.score == pytest.approx(0.8)
    assert list(p.bbox_xyxy) == [
        11.0,
        12.0,
        31.0,
        92.0,
    ]  # what the tracker smoothed, not the raw box
    assert p.keypoints[0, 2] == 0.0 and p.keypoints[1, 2] == pytest.approx(0.9)
    assert p.keypoints.shape == (NUM_KEYPOINTS, 3)
    assert assemble_people(res, np.zeros((0, 8)), "c") == []
    assert assemble_people(types.SimpleNamespace(keypoints=None), rows, "c") == []


def test_a_tracker_setup_that_cannot_be_shared_is_reported_up_front():
    def refuse():
        raise GroupUnsupportedError("re-identification needs a model of its own per camera")

    with pytest.raises(GroupUnsupportedError, match="re-identification"):
        PoseGroup(PoseConfig(device="cpu"), model=FakeModel(), tracker_factory=refuse)


def test_threads_may_share_the_model_but_never_use_it_at_the_same_time():
    inside, overlaps = [0], []

    class Slow(FakeModel):
        def predict(self, images, **kw):
            inside[0] += 1
            overlaps.append(inside[0])
            import time

            time.sleep(0.02)
            inside[0] -= 1
            return super().predict(images, **kw)

    g = group(Slow())
    threads = [
        threading.Thread(target=lambda c=c: [g.track(c, frame(c, 1)) for _ in range(5)])
        for c in "abcd"
    ]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert max(overlaps) == 1


# ------------------------------------------------------------------------------- equipment


def _equipment_group(model=None):
    return EquipmentGroup(
        EquipmentConfig(device="cpu", labels=["sports ball"]), model=model or FakeModel()
    )


class BallModel(FakeModel):
    def predict(self, images, **kw):
        self.calls.append(len(images))
        out = []
        for img in images:
            n = int(img[0, 0, 0])
            r = FakeResult(0)
            r.boxes = FakeBoxes(
                [[5.0 * i, 5, 5.0 * i + 8, 13] for i in range(n)], [0.4] * n, [32] * n
            )
            out.append(r)
        return out


def test_equipment_of_many_cameras_is_detected_in_one_pass_and_filtered_by_label():
    model = BallModel()
    g = _equipment_group(model)
    out = g.detect_many({"a": frame("a", 1), "b": frame("b", 2)})
    assert model.calls == [2]
    assert [len(out["a"]), len(out["b"])] == [1, 2]
    assert out["b"][0].label == "sports ball" and out["b"][0].camera_id == "b"
    one = EquipmentView(g, "a").detect(frame("a", 3))
    assert len(one) == 3 and g.detect_many({}) == {}


def test_an_equipment_model_without_the_wanted_classes_is_refused():
    class Other(FakeModel):
        names: ClassVar[dict[int, str]] = {0: "person"}

    with pytest.raises(ValueError, match="none of"):
        _equipment_group(Other())


def test_tiled_inference_is_not_shared():
    with pytest.raises(GroupUnsupportedError, match="SAHI"):
        EquipmentGroup(EquipmentConfig(use_sahi=True), model=FakeModel())


# ------------------------------------------------------------------------------- the pipeline


class Sink:
    def __init__(self):
        self.results = []

    def write(self, r):
        self.results.append(r)

    def close(self):
        pass


class Once:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def _pipeline(pose_model, equip_model, cams):
    pg, eg = group(pose_model), _equipment_group(equip_model)
    pose = {c: PoseView(pg, c) for c in cams}
    equip = {c: EquipmentView(eg, c) for c in cams}
    cfg = Config()
    cfg.runtime.max_camera_failures = 3
    hub = OutputHub(list(cams), tile_width=64)
    return Live2DPipeline(cfg, Once(), pose, equip, Sink(), hub), pg


def _set(index, **people):
    return SyncedFrameSet(index, index * 0.1, {c: frame(c, n, index) for c, n in people.items()})


def test_the_pipeline_detects_all_cameras_of_a_set_in_one_batch_per_model():
    pm, em = FakeModel(), BallModel()
    pipe, _ = _pipeline(pm, em, ["a", "b", "c"])
    res = pipe.process(_set(0, a=1, b=2, c=1))
    assert pm.calls == [3] and em.calls == [3]  # not three calls each
    assert {c: len(o.people) for c, o in res.cameras.items()} == {"a": 1, "b": 2, "c": 1}
    assert pipe.timer.mean_ms()["3a_pose"] >= 0


def test_a_camera_joining_and_leaving_the_pipeline_is_tracked_and_then_forgotten():
    pm, em = FakeModel(), BallModel()
    pipe, pg = _pipeline(pm, em, ["a"])
    pipe.process(_set(0, a=1))
    pipe.add_camera("late", PoseView(pg, "late"), EquipmentView(_equipment_group(em), "late"))
    res = pipe.process(_set(1, a=1, late=2))
    assert len(res.cameras["late"].people) == 2
    pipe.forget("late")
    assert "late" not in pg.cameras
    res = pipe.process(_set(2, a=1, late=2))  # a late frame of a camera that left is ignored
    assert set(res.cameras) == {"a"}


def test_a_camera_that_keeps_failing_stops_the_run_but_one_bad_frame_does_not():
    pm = FakeModel(fail_on={9})
    pipe, _ = _pipeline(pm, BallModel(), ["a", "b"])
    for i in range(2):  # two bad frames in a row: tolerated (limit is 3)
        res = pipe.process(_set(i, a=1, b=9))
        assert len(res.cameras["a"].people) == 1 and res.cameras["b"].people == []
    pipe.process(_set(2, a=1, b=1))  # a good frame resets the count
    for i in range(3, 5):
        pipe.process(_set(i, a=1, b=9))
    with pytest.raises(CameraFailureError, match="pose failed 3 consecutive"):
        pipe.process(_set(5, a=1, b=9))


# ------------------------------------------------------------------------------- shared weights


def test_the_weights_are_loaded_once_however_many_cameras_ask(monkeypatch):
    loaded = []

    class YOLO:
        def __init__(self, weights):
            loaded.append(weights)

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=YOLO))
    forget_models()
    try:
        a, lock_a = shared_model("pose.pt", "cpu")
        b, lock_b = shared_model("pose.pt", "cpu")
        c, _ = shared_model("balls.pt", "cpu")
        d, _ = shared_model("pose.pt", "cuda:0")
        assert a is b and lock_a is lock_b and c is not a and d is not a
        assert loaded == ["pose.pt", "balls.pt", "pose.pt"]
    finally:
        forget_models()

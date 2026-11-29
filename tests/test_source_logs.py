"""Every source writes its tracking data to a tracking file of its own, by default."""

import json

import numpy as np
import pytest

from sportstrack.config import Config
from sportstrack.export import TrackingLog
from sportstrack.live import SourceLogs, source_log_name
from sportstrack.skeleton import NUM_KEYPOINTS
from sportstrack.types import (
    CameraObservations2D,
    EquipmentDetection2D,
    FrameResult2D,
    PersonDetection2D,
)


def person(cid, track, x=100.0):
    kp = np.column_stack(
        [
            np.linspace(x, x + 20, NUM_KEYPOINTS),
            np.linspace(50, 150, NUM_KEYPOINTS),
            np.full(NUM_KEYPOINTS, 0.9),
        ]
    )
    return PersonDetection2D(cid, track, np.array([x, 50.0, x + 20, 150.0]), 0.9, kp)


def obs(cid, track=1, x=100.0):
    return CameraObservations2D(
        [person(cid, track, x)],
        [EquipmentDetection2D(cid, "sports ball", np.array([1.0, 2.0, 5.0, 6.0]), 0.5)],
    )


def result(i, cams, t=None):
    return FrameResult2D(i, i * 0.1 if t is None else t, {c: obs(c, track=i + 1) for c in cams})


@pytest.fixture
def logs(tmp_path):
    made = []

    def make(**kw):
        s = SourceLogs(
            tmp_path, Config(), 30.0, device_of=lambda cid: f"rtsp://***@host/{cid}", **kw
        )
        made.append(s)
        return s

    yield make
    for s in made:
        s.close()


def test_every_source_gets_a_tracking_file_that_holds_only_its_own_data(tmp_path, logs):
    s = logs()
    for i in range(4):
        s.write(result(i, ["door", "yard"]))
    s.close()
    assert sorted(p.name for p in tmp_path.glob("tracking_*.jsonl")) == [
        "tracking_door.jsonl",
        "tracking_yard.jsonl",
    ]
    for cid in ("door", "yard"):
        log = TrackingLog(tmp_path / f"tracking_{cid}.jsonl")  # a complete tracking log
        assert log.mode == "2d" and log.camera_ids == [cid]
        frames = list(log.frames2d())
        assert len(frames) == 4
        assert all(list(f.cameras) == [cid] for f in frames)  # nothing of the other source
        assert [f.set_index for f in frames] == [0, 1, 2, 3]  # which set of tracking.jsonl
        assert frames[2].cameras[cid].people[0].local_track_id == 3
        assert len(frames[2].cameras[cid].equipment) == 1
        end = log.end_record()
        assert end is not None and end["frames"] == 4 and end["closed_cleanly"] is True
        assert log.header["cameras"] == {cid: {"device": f"rtsp://***@host/{cid}"}}
        assert log.metadata["live"]["source"] == {"id": cid, "file_segment": 1}


def test_a_source_that_joins_later_starts_its_file_with_its_first_frame(tmp_path, logs):
    s = logs()
    for i in range(3):
        s.write(result(i, ["a"]))
    for i in range(3, 6):
        s.write(result(i, ["a", "b"]))
    s.close()
    b = list(TrackingLog(tmp_path / "tracking_b.jsonl").frames2d())
    assert [f.frame_index for f in b] == [0, 1, 2]  # its own count ...
    assert [f.set_index for f in b] == [3, 4, 5]  # ... and where it sits in tracking.jsonl
    assert len(list(TrackingLog(tmp_path / "tracking_a.jsonl").frames2d())) == 6


def test_a_source_that_leaves_has_its_file_finished_and_a_returning_one_continues_in_a_new_file(
    tmp_path, logs
):
    s = logs()
    s.write(result(0, ["a", "b"]))
    s.write(result(1, ["a", "b"]))
    s.finish("b")  # b left
    s.write(result(2, ["a", "b"]))  # a frame of b that was still on its way is dropped
    first = TrackingLog(tmp_path / "tracking_b.jsonl")
    assert first.end_record() is not None and first.end_record()["frames"] == 2  # complete now
    s.begin("b")  # it is back
    s.write(result(3, ["a", "b"]))
    s.write(result(4, ["a", "b"]))
    s.close()
    again = TrackingLog(tmp_path / "tracking_b_2.jsonl")
    assert [f.set_index for f in again.frames2d()] == [3, 4]
    assert [f.frame_index for f in again.frames2d()] == [2, 3]  # the count carries on
    assert again.metadata["live"]["source"]["file_segment"] == 2
    assert s.paths["b"] == [tmp_path / "tracking_b.jsonl", tmp_path / "tracking_b_2.jsonl"]
    assert s.file_of("b") == "tracking_b_2.jsonl" and s.file_of("a") == "tracking_a.jsonl"
    assert s.file_of("never-seen") is None


def test_file_names_are_safe_and_never_collide(tmp_path, logs):
    assert source_log_name("cam", 1) == "tracking_cam.jsonl"
    assert source_log_name("cam", 3) == "tracking_cam_3.jsonl"
    s = logs()
    s.write(result(0, ["front door", "front_door", "../../etc/x", "ä"]))
    s.close()
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == [
        "tracking_etc_x.jsonl",
        "tracking_front_door-2.jsonl",
        "tracking_front_door.jsonl",
        "tracking_source.jsonl",
    ]
    assert all(p.parent == tmp_path for p in s.paths.get("../../etc/x", []))  # stays in the folder


def test_a_file_that_cannot_be_written_never_stops_the_tracking(
    tmp_path, logs, monkeypatch, caplog
):
    import sportstrack.live.sourcelogs as mod

    real = mod.JsonlExporter

    def broken(path, *a, **kw):
        if "bad" in str(path):
            raise OSError("disk full")
        return real(path, *a, **kw)

    monkeypatch.setattr(mod, "JsonlExporter", broken)
    s = logs()
    for i in range(3):
        s.write(result(i, ["bad", "good"]))  # does not raise
    s.close()
    assert len(list(TrackingLog(tmp_path / "tracking_good.jsonl").frames2d())) == 3
    assert not (tmp_path / "tracking_bad.jsonl").exists()
    assert caplog.text.count("cannot write its tracking file") == 1  # said once, not every frame


def test_a_frame_for_a_file_that_is_just_being_closed_is_dropped_quietly(tmp_path, logs):
    s = logs()
    s.write(result(0, ["a"]))
    writer = s._writers["a"]
    writer.close()  # as if the source had left in the middle of a write
    s.write(result(1, ["a"]))  # the closed writer ignores it
    s.close()
    assert len(list(TrackingLog(tmp_path / "tracking_a.jsonl").frames2d())) == 1


def test_the_combined_record_format_is_unchanged_without_a_set_index(tmp_path):
    from sportstrack.export import JsonlExporter, build_metadata

    path = tmp_path / "t.jsonl"
    w = JsonlExporter(path, build_metadata(Config(), ["a"], 30.0), mode="2d", cameras={"a": {}})
    w.write(result(0, ["a"]))
    w.close()
    line = json.loads(path.read_text().splitlines()[1])
    assert "set_index" not in line  # tracking.jsonl is as it was
    assert next(TrackingLog(path).frames2d()).set_index is None

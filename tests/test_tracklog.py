import json

import numpy as np
import pytest
import yaml

from sportstrack.cli import main
from sportstrack.config import Config
from sportstrack.export import (
    LOG_FORMAT,
    JsonlExporter,
    LogFormatError,
    TrackingLog,
    build_metadata,
    frame2d_from_dict,
    frame2d_to_dict,
    frame_from_dict,
)
from sportstrack.pipeline import build_synthetic_pipeline
from sportstrack.skeleton import NUM_KEYPOINTS
from sportstrack.synthetic import SyntheticScene
from sportstrack.types import (
    Ball2D,
    CameraObservations2D,
    EquipmentDetection2D,
    EventType,
    FrameResult,
    FrameResult2D,
    InteractionEvent,
    PersonDetection2D,
)

from .conftest import make_equipment, make_player


@pytest.fixture(scope="module")
def run3d(tmp_path_factory):
    out = tmp_path_factory.mktemp("log3d")
    cfg = Config()
    cfg.export.overlays = False
    cfg.export.formats = ["jsonl"]
    scene = SyntheticScene(n_players=2, n_cameras=4, n_frames=45, ball_miss_prob=0.1)
    frames: list[FrameResult] = []
    build_synthetic_pipeline(cfg, scene, out).run(on_frame=frames.append)
    return out / "tracking.jsonl", frames


def test_header_records_the_tracking_parameters(run3d):
    path, _ = run3d
    first = json.loads(path.read_text().splitlines()[0])
    assert first["type"] == "header" and first["format"] == LOG_FORMAT and first["mode"] == "3d"
    meta = first["metadata"]
    assert meta["config"]["fusion"]["epipolar_max_dist_m"] == 0.5
    assert meta["config"]["filtering"]["max_gap_frames"] == 5
    assert meta["keypoint_names"][0] == "nose" and meta["cameras"] == [
        "cam1",
        "cam2",
        "cam3",
        "cam4",
    ]
    log = TrackingLog(path)
    assert log.config == meta["config"] and log.camera_ids == meta["cameras"]


def test_every_line_is_standalone_strict_json(run3d):
    path, frames = run3d
    lines = path.read_text().splitlines()
    assert len(lines) == len(frames) + 2  # header + frames + end
    for ln in lines:
        json.loads(ln, parse_constant=lambda c: pytest.fail(f"non-JSON constant {c}"))
    assert json.loads(lines[-1])["type"] == "end"


def test_round_trip_is_lossless_to_the_logged_precision(run3d):
    path, frames = run3d
    back = list(TrackingLog(path).frames())
    assert len(back) == len(frames)
    for a, b in zip(frames, back, strict=True):
        assert (a.frame_index, a.timestamp) == pytest.approx((b.frame_index, b.timestamp), abs=1e-5)
        assert [p.global_id for p in a.players] == [p.global_id for p in b.players]
        for pa, pb in zip(a.players, b.players, strict=True):
            assert np.allclose(pa.keypoints, pb.keypoints, atol=1e-4, equal_nan=True)
            assert (
                np.allclose(
                    pa.keypoint_velocity_mps, pb.keypoint_velocity_mps, atol=1e-4, equal_nan=True
                )
                if pa.keypoint_velocity_mps is not None
                else pb.keypoint_velocity_mps is None
            )
            assert np.array_equal(pa.n_views, pb.n_views)
            assert pa.source_tracks == pb.source_tracks
            assert pa.joint_angles_deg.keys() == pb.joint_angles_deg.keys()
            assert pb.root_speed_mps == pytest.approx(pa.root_speed_mps, abs=1e-3, nan_ok=True)
        for ea, eb in zip(a.equipment, b.equipment, strict=True):
            assert (ea.track_id, ea.label, ea.observed) == (eb.track_id, eb.label, eb.observed)
            assert np.allclose(ea.position, eb.position, atol=1e-4)
            assert np.allclose(ea.velocity, eb.velocity, atol=1e-4)


def test_summary_and_clean_end(run3d):
    path, frames = run3d
    log = TrackingLog(path)
    info = log.summary()
    assert (
        info["frames"] == len(frames)
        and info["closed_cleanly"]
        and info["unique_player_ids"] == [1, 2]
    )
    assert info["duration_s"] == pytest.approx(frames[-1].timestamp - frames[0].timestamp, abs=1e-3)
    assert log.end_record()["frames"] == len(frames)


def test_events_survive_the_round_trip(tmp_path):
    ev = InteractionEvent(EventType.STRIKE, 4, 0.13, 2, 1, "right_wrist", 0.21, 12.5)
    frame = FrameResult(4, 0.13, [make_player(2)], [make_equipment((1, 2, 3), (0, 0, -1))], [ev])
    w = JsonlExporter(tmp_path / "t.jsonl", build_metadata(Config(), ["c"], 30.0))
    w.write(frame)
    w.close()
    (back,) = TrackingLog(tmp_path / "t.jsonl").frames()
    assert back.events[0].type is EventType.STRIKE and back.events[0].keypoint == "right_wrist"
    assert back.events[0].equipment_speed_mps == pytest.approx(12.5)
    assert np.isnan(back.players[0].keypoints).all()  # unreconstructed stays NaN (null in the file)


def test_crash_leaves_a_readable_log(run3d, tmp_path):
    path, _ = run3d
    lines = path.read_text().splitlines()
    cut = tmp_path / "crashed.jsonl"
    cut.write_text(
        "\n".join(lines[:21]) + "\n" + lines[21][: len(lines[21]) // 2]
    )  # torn last line
    log = TrackingLog(cut)
    assert len(list(log.frames())) == 20
    assert log.corrupt_lines == 1 and log.end_record() is None
    info = log.summary()
    assert info["frames"] == 20 and not info["closed_cleanly"] and info["corrupt_lines"] == 1


def test_readable_while_the_session_is_still_writing(tmp_path):
    w = JsonlExporter(tmp_path / "live.jsonl", build_metadata(Config(), ["c"], 30.0), flush_every=1)
    w.write(FrameResult(0, 0.0, [make_player(1)]))
    log = TrackingLog(tmp_path / "live.jsonl")  # file still open for writing
    assert len(list(log.frames())) == 1 and log.end_record() is None
    w.write(FrameResult(1, 0.1))
    assert len(list(TrackingLog(tmp_path / "live.jsonl").frames())) == 2
    w.close()
    w.close()  # idempotent
    w.write(FrameResult(2, 0.2))  # writes after close are ignored, not errors
    assert len(list(TrackingLog(tmp_path / "live.jsonl").frames())) == 2


def test_rejects_files_that_are_not_logs(tmp_path):
    (tmp_path / "x.jsonl").write_text('{"hello": 1}\n')
    with pytest.raises(LogFormatError, match="not a"):
        TrackingLog(tmp_path / "x.jsonl")
    (tmp_path / "y.jsonl").write_text("not json\n")
    with pytest.raises(LogFormatError, match="not JSON"):
        TrackingLog(tmp_path / "y.jsonl")
    with pytest.raises(LogFormatError, match="cannot read"):
        TrackingLog(tmp_path / "missing.jsonl")
    (tmp_path / "z.jsonl").write_text(json.dumps({"format": LOG_FORMAT, "log_version": 99}) + "\n")
    with pytest.raises(LogFormatError, match="newer"):
        TrackingLog(tmp_path / "z.jsonl")


def test_invalid_mode_rejected(tmp_path):
    with pytest.raises(ValueError):
        JsonlExporter(tmp_path / "a.jsonl", {}, mode="4d")


def _frame2d(i=0):
    kp = np.zeros((NUM_KEYPOINTS, 3))
    kp[:, 0], kp[:, 1], kp[:, 2] = (
        np.linspace(100, 120, NUM_KEYPOINTS),
        np.linspace(50, 150, NUM_KEYPOINTS),
        0.9,
    )
    kp[3, 2] = 0.0  # one undetected keypoint
    person = PersonDetection2D("cam", 5, np.array([95.0, 45, 125, 155]), 0.87, kp)
    ball = EquipmentDetection2D("cam", "sports ball", np.array([10.0, 10, 20, 20]), 0.55)
    return FrameResult2D(i, i / 30, {"cam": CameraObservations2D([person], [ball])})


def test_2d_frames_round_trip_with_angles(tmp_path):
    d = frame2d_to_dict(_frame2d())
    assert d["cameras"]["cam"]["people"][0]["joint_angles_deg_2d"].keys() >= {
        "left_knee",
        "right_elbow",
    }
    back = frame2d_from_dict(d)
    p = back.cameras["cam"].people[0]
    assert p.local_track_id == 5 and p.score == pytest.approx(0.87)
    assert p.keypoints[3, 2] == 0.0 and p.keypoints[0, 2] == pytest.approx(0.9)
    assert back.cameras["cam"].equipment[0].label == "sports ball"

    w = JsonlExporter(tmp_path / "t2.jsonl", build_metadata(Config(), ["cam"], 30.0), mode="2d")
    for i in range(3):
        w.write(_frame2d(i))
    w.close()
    log = TrackingLog(tmp_path / "t2.jsonl")
    assert log.mode == "2d" and len(list(log.frames2d())) == 3
    assert log.summary()["people_detections_per_camera"] == {"cam": 3}
    with pytest.raises(LogFormatError, match="2d log"):
        list(log.frames())


def test_missing_keypoint_angles_are_omitted_not_wrong():
    d = frame2d_to_dict(_frame2d())["cameras"]["cam"]["people"][0]["joint_angles_deg_2d"]
    assert "left_ear" not in d
    kp = np.zeros((NUM_KEYPOINTS, 3))
    assert (
        frame2d_to_dict(
            FrameResult2D(
                0,
                0.0,
                {"c": CameraObservations2D([PersonDetection2D("c", 1, np.zeros(4), 0.5, kp)])},
            )
        )["cameras"]["c"]["people"][0]["joint_angles_deg_2d"]
        == {}
    )


def test_frame_from_dict_accepts_plain_json_frames():
    """Frames from the (non-extended) tracking.json schema load too, minus velocity vectors."""
    from sportstrack.export import frame_to_dict

    plain = frame_to_dict(FrameResult(3, 0.1, [make_player(1)], [make_equipment((1, 2, 3))]))
    back = frame_from_dict(plain)
    assert back.players[0].global_id == 1 and back.players[0].keypoint_velocity_mps is None
    assert np.allclose(back.equipment[0].position, [1, 2, 3])


# ------------------------------------------------------------------------------- CSV + CLI


def test_log_to_csv_3d(run3d, tmp_path):
    path, _ = run3d
    files = TrackingLog(path).to_csv(tmp_path)
    assert {f.name for f in files} == {
        "players.csv",
        "joint_angles.csv",
        "equipment.csv",
        "events.csv",
    }
    assert (
        (tmp_path / "players.csv")
        .read_text()
        .splitlines()[0]
        .startswith("frame_index,timestamp_s,global_id")
    )
    assert len((tmp_path / "players.csv").read_text().splitlines()) > 100


def test_log_to_csv_2d(tmp_path):
    w = JsonlExporter(tmp_path / "t2.jsonl", build_metadata(Config(), ["cam"], 30.0), mode="2d")
    w.write(_frame2d())
    w.close()
    files = TrackingLog(tmp_path / "t2.jsonl").to_csv(tmp_path / "csv")
    rows = (tmp_path / "csv" / "people2d.csv").read_text().splitlines()
    assert rows[0].startswith("frame_index,timestamp_s,camera,local_track_id,keypoint")
    assert len(rows) == 1 + (NUM_KEYPOINTS - 1)  # the undetected keypoint is skipped
    assert "sports ball" in (tmp_path / "csv" / "equipment2d.csv").read_text() and len(files) == 2


def test_cli_log_info_show_csv(run3d, tmp_path, capsys):
    path, _ = run3d
    assert main(["log", "info", str(path), "--config"]) == 0
    out = capsys.readouterr().out
    assert "mode        3D" in out and "players     [1, 2]" in out and "finished    cleanly" in out
    assert "epipolar_max_dist_m: 0.5" in out

    assert main(["log", "show", str(path), "--frame", "20", "--player", "2"]) == 0
    out = capsys.readouterr().out
    assert "frame 20" in out and "player 2" in out and "player 1" not in out and "left_knee=" in out

    assert main(["log", "show", str(path), "--frame", "9999"]) == 1
    assert main(["log", "csv", str(path), "--out", str(tmp_path / "c")]) == 0
    assert (tmp_path / "c" / "players.csv").exists()


def test_cli_log_rejects_foreign_files(tmp_path, capsys):
    f = tmp_path / "x.txt"
    f.write_text("hello\n")
    assert main(["log", "info", str(f)]) == 2
    assert "error:" in capsys.readouterr().err


def test_cli_log_show_2d(tmp_path, capsys):
    w = JsonlExporter(tmp_path / "t2.jsonl", build_metadata(Config(), ["cam"], 30.0), mode="2d")
    w.write(_frame2d(7))
    w.close()
    assert main(["log", "show", str(tmp_path / "t2.jsonl"), "--camera", "cam"]) == 0
    out = capsys.readouterr().out
    assert "frame 7" in out and "track 5" in out and "2D angles" in out and "sports ball" in out
    assert yaml.safe_load("a: 1") == {"a": 1}


def test_track_fields_survive_the_schema(tmp_path):
    from sportstrack.export.schema import frame_to_dict
    from sportstrack.export.tracklog import frame_from_dict
    from sportstrack.types import Equipment3D, FrameResult
    from tests.conftest import make_player

    p = make_player(4)
    p.predicted, p.team = True, 2
    p.root_filtered, p.root_velocity_mps = np.array([1.0, 2.0, 0.9]), np.array([3.0, 0.0, 0.0])
    ball = Equipment3D(1, "sports ball", np.zeros(3), np.zeros(3), False, 0.8, held_by=4)
    back = frame_from_dict(frame_to_dict(FrameResult(0, 0.0, [p], [ball], []), extended=True))
    (q,), (e,) = back.players, back.equipment
    assert q.predicted and q.team == 2
    assert np.allclose(q.root, [1.0, 2.0, 0.9]) and q.root_speed_mps == pytest.approx(3.0)
    assert e.held_by == 4 and not e.observed
    plain = frame_from_dict(
        frame_to_dict(FrameResult(0, 0.0, [make_player(5)], [], []), extended=True)
    )
    assert plain.players[0].team is None and not plain.players[0].predicted


def test_ball_tracks_survive_the_2d_log_and_are_absent_when_there_are_none(tmp_path):
    ball = Ball2D(
        3, np.array([120.5, 80.25]), np.array([116.0, 76.0, 125.0, 84.5]), 0.42, False,
        np.array([300.0, -120.0]), hits=7, primary=True,
    )  # fmt: skip
    frame = FrameResult2D(4, 0.133, {"cam": CameraObservations2D(ball_tracks=[ball])})
    d = frame2d_to_dict(frame)["cameras"]["cam"]["ball_tracks"][0]
    assert d["track_id"] == 3 and d["primary"] is True and d["observed"] is False
    assert d["center_xy"] == [120.5, 80.25] and d["velocity_px_s"] == [300.0, -120.0]
    back = frame2d_from_dict(frame2d_to_dict(frame)).cameras["cam"].ball_tracks[0]
    assert (back.track_id, back.hits, back.primary, back.observed) == (3, 7, True, False)
    assert np.allclose(back.center, [120.5, 80.25]) and np.allclose(
        back.bbox_xyxy, [116, 76, 125, 84.5]
    )
    assert np.allclose(back.velocity, [300, -120]) and back.score == pytest.approx(0.42)
    assert "ball_tracks" not in frame2d_to_dict(_frame2d())["cameras"]["cam"]
    assert frame2d_from_dict(frame2d_to_dict(_frame2d())).cameras["cam"].ball_tracks == []


def test_cameras_that_join_while_the_session_runs_are_known_to_the_reader(tmp_path):
    w = JsonlExporter(
        tmp_path / "t.jsonl",
        build_metadata(Config(), ["cam1"], 30.0),
        mode="2d",
        cameras={"cam1": {"device": "/dev/video0"}},
    )
    w.write(_frame2d(0))
    w.write_event(
        "camera", {"event": "added", "id": "late", "device": "rtsp://h/x", "start_s": 1.5}
    )
    w.set_cameras({"cam1": {"device": "/dev/video0"}, "late": {"device": "rtsp://h/x"}})
    w.write(_frame2d(1))
    w.write_event("camera", {"event": "removed", "id": "cam1", "start_s": 2.0})
    w.close()
    log = TrackingLog(tmp_path / "t.jsonl")
    assert log.camera_ids == ["cam1", "late"]
    assert log.cameras["late"]["device"] == "rtsp://h/x" and "cam1" in log.cameras
    assert [(e["event"], e["id"]) for e in log.camera_events()] == [
        ("added", "late"),
        ("removed", "cam1"),
    ]
    assert len(list(log.frames2d())) == 2  # events are not frames
    assert log.end_record()["closed_cleanly"]


def test_a_crashed_session_still_lists_the_cameras_it_started_with(tmp_path):
    w = JsonlExporter(
        tmp_path / "t.jsonl",
        build_metadata(Config(), ["cam1"], 30.0),
        mode="2d",
        cameras={"cam1": {"device": "d"}},
    )
    w.write(_frame2d(0))
    w._fh.flush()  # no close(): the process died
    log = TrackingLog(tmp_path / "t.jsonl")
    assert log.camera_ids == ["cam1"] and log.end_record() is None


def test_the_end_record_is_found_even_when_hundreds_of_cameras_made_it_long(tmp_path):
    cams = {f"cam{i}": {"device": f"rtsp://host{i}/some/long/path/{i}"} for i in range(600)}
    w = JsonlExporter(tmp_path / "t.jsonl", build_metadata(Config(), ["cam0"], 30.0), mode="2d")
    w.write(_frame2d(0))
    w.set_cameras(cams)
    w.close()
    assert (tmp_path / "t.jsonl").stat().st_size > 30_000
    log = TrackingLog(tmp_path / "t.jsonl")
    assert log.end_record()["closed_cleanly"] and len(log.cameras) == 600

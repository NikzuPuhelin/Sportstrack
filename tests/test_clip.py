"""Offline clip tracking: every frame, the data on disk, the parameters in the text file.

Only the neural networks are faked (scripted detections by frame index); the video file, the
tracking, the exports and the readers are the production code.
"""

import csv
import json

import cv2
import numpy as np
import pytest
import yaml

from sportstrack.cli import main
from sportstrack.clip import ClipError, ClipOptions, ReplayDetections, track_clip
from sportstrack.clipio import (
    BALL_COLUMNS,
    PLAYER_COLUMNS,
    read_clip_text,
    write_clip_text,
)
from sportstrack.config import Config
from sportstrack.evaluation import read_mot_txt
from sportstrack.export import TrackingLog
from sportstrack.skeleton import NUM_KEYPOINTS
from sportstrack.types import CameraFrame, EquipmentDetection2D, PersonDetection2D

W, H, FPS, N, CUT_AT = 320, 240, 30.0, 40, 26


def make_video(path, n=N, cut_at=None):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(n):
        if cut_at is not None and i >= cut_at:
            img = np.zeros((H, W, 3), np.uint8)
            img[:] = (30, 30, 220)  # a different scene: red
            img[: H // 2] = (220, 60, 30)
        else:
            img = np.full((H, W, 3), (60, 140, 60), np.uint8)  # grass
        cv2.circle(img, (20 + 6 * i, 100), 4, (255, 255, 255), -1)
        vw.write(img)
    vw.release()
    return path


def person(pid, cx, cy, score=0.9):
    kp = np.zeros((NUM_KEYPOINTS, 3))
    kp[:, 0] = cx + np.linspace(-6, 6, NUM_KEYPOINTS)
    kp[:, 1] = cy + np.linspace(-30, 30, NUM_KEYPOINTS)
    kp[:, 2] = 0.9
    kp[:3, 2] = 0.0  # a few keypoints below the confidence floor
    return PersonDetection2D(
        "cam1", pid, np.array([cx - 15, cy - 35, cx + 15, cy + 35.0]), score, kp
    )


class ScriptedPose:
    """Two players; the second is not found in frames 12-14.  Counts resets (shot cuts)."""

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1

    def track(self, frame: CameraFrame):
        i = frame.index
        out = [person(1, 60 + 2 * i, 120)]
        if not 12 <= i <= 14:
            out.append(person(2, 250 - 2 * i, 160))
        return out


class ScriptedBall:
    """A ball crossing the picture (not seen in frames 18-20), plus a one-frame false positive."""

    def detect(self, frame: CameraFrame):
        i = frame.index
        out = []
        if not 18 <= i <= 20:
            c = (20 + 6 * i, 100)
            out.append(
                EquipmentDetection2D(
                    "cam1", "sports ball", np.array([c[0] - 4.0, c[1] - 4, c[0] + 4, c[1] + 4]), 0.5
                )
            )
        if i == 5:
            out.append(
                EquipmentDetection2D("cam1", "sports ball", np.array([200.0, 30, 210, 40]), 0.4)
            )
        return out


def options(video, out, **kw):
    kw.setdefault("overlay", True)
    kw.setdefault("argv", ["sportstrack", "track-video", "play.mp4"])
    kw.setdefault("announce", lambda _msg: None)
    return ClipOptions(video=video, out_dir=out, **kw)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    return make_video(tmp_path_factory.mktemp("clip") / "play.mp4")


@pytest.fixture(scope="module")
def run(video, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    pose = ScriptedPose()
    result = track_clip(Config(), options(video, out), pose, ScriptedBall())
    return result, pose


# ------------------------------------------------------------------------------- the files


def test_every_file_is_written(run):
    result, _ = run
    expected = {
        "tracking.jsonl", "tracking.txt", "players.csv", "ball.csv", "ball_candidates.csv",
        "mot_players.txt", "config.yaml", "parameters.yaml", "summary.json", "report.txt",
        "overlay.mp4",
    }  # fmt: skip
    assert set(result.files) == expected
    for name in expected:
        assert (result.out_dir / name).stat().st_size > 0, name


def test_every_frame_is_processed_and_logged(run):
    result, _ = run
    assert result.summary["frames"] == N
    log = TrackingLog(result.out_dir / "tracking.jsonl")
    frames = list(log.frames2d())
    assert [f.frame_index for f in frames] == list(range(N))
    assert frames[1].timestamp == pytest.approx(1 / FPS, abs=1e-3)  # the log keeps ms
    assert log.end_record()["frames"] == N


def test_the_text_file_carries_every_parameter_and_the_tables(run):
    result, _ = run
    data = read_clip_text(result.out_dir / "tracking.txt")
    head, tables = data["header"], data["tables"]
    assert {"run", "software", "video", "players.detector", "players.tracker", "ball.detector",
            "ball.tracker", "shots", "coordinates"} <= set(head)  # fmt: skip
    assert head["video"]["frames_processed"] == N
    assert head["video"]["fps"] == pytest.approx(FPS)
    assert head["video"]["file"] == "play.mp4" and len(head["video"]["sha256"]) == 64
    assert head["players.detector"]["imgsz"] == 640
    assert head["players.tracker"]["tracker"] == "botsort.yaml"
    assert head["ball.detector"]["conf_min"] == pytest.approx(0.15)
    assert head["ball.tracker"]["confirm_hits"] == 3
    assert head["coordinates"]["units"] == "pixels"
    assert all(not k.startswith("[") for sect in head.values() for k in sect)  # notes stay notes
    assert set(tables) == {"players", "ball", "ball_candidates"}
    assert list(tables["players"][0]) == PLAYER_COLUMNS
    assert list(tables["ball"][0]) == BALL_COLUMNS


def test_the_player_table_is_exact(run):
    result, _ = run
    rows = read_clip_text(result.out_dir / "tracking.txt")["tables"]["players"]
    assert len(rows) == 2 * N - 3
    first = rows[0]
    assert (first["frame"], first["id"]) == (0, 1)
    assert (first["x1"], first["y1"], first["x2"], first["y2"]) == (45.0, 85.0, 75.0, 155.0)
    assert (first["foot_x"], first["foot_y"]) == (60.0, 155.0)
    assert first["keypoints"] == NUM_KEYPOINTS - 3
    assert {r["id"] for r in rows} == {1, 2}
    assert not any(r["frame"] in (12, 13, 14) and r["id"] == 2 for r in rows)


def test_the_ball_is_found_bridged_and_the_stray_point_is_not_a_ball(run):
    result, _ = run
    rows = read_clip_text(result.out_dir / "tracking.txt")["tables"]["ball"]
    prim = {r["frame"]: r for r in rows if r["primary"] == 1}
    assert min(prim) == 2  # confirmed on the third sighting
    assert {r["track_id"] for r in rows} == {1}
    assert all(prim[f]["state"] == "predicted" for f in (18, 19, 20))
    assert all(prim[f]["state"] == "detected" for f in (10, 25, 39))
    assert prim[19]["cx"] == pytest.approx(20 + 6 * 19, abs=12)
    assert 5 not in prim or abs(prim[5]["cx"] - 205) > 50  # (205, 35) was never the ball
    cands = read_clip_text(result.out_dir / "tracking.txt")["tables"]["ball_candidates"]
    assert any(c["frame"] == 5 and c["cx"] == 205.0 for c in cands)  # ... but it is on record
    assert result.summary["ball"]["frames_predicted"] == 3


def test_the_log_replays_the_ball_tracks(run):
    result, _ = run
    log = TrackingLog(result.out_dir / "tracking.jsonl")
    last = list(log.frames2d())[-1].cameras["cam1"]
    assert len(last.people) == 2
    (ball,) = last.ball_tracks
    assert ball.primary and ball.observed and ball.hits > 10
    assert ball.center[0] == pytest.approx(20 + 6 * (N - 1), abs=6)
    assert ball.velocity[0] == pytest.approx(6 * FPS, rel=0.3)
    assert [e.label for e in last.equipment] == ["sports ball"]


def test_csv_and_mot_tables_agree_with_the_text_file(run):
    result, _ = run
    with open(result.out_dir / "players.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2 * N - 3
    assert {"x1", "foot_y", "keypoints_confident", "nose_x", "right_ankle_conf"} <= set(rows[0])
    assert float(rows[0]["nose_conf"]) == 0.0 and float(rows[0]["right_ankle_conf"]) == 0.9
    with open(result.out_dir / "ball.csv", newline="", encoding="utf-8") as fh:
        assert next(iter(csv.reader(fh))) == BALL_COLUMNS
    mot = read_mot_txt(result.out_dir / "mot_players.txt")
    assert len(mot) == N and sorted(mot[0]) == [1, 2] and sorted(mot[13]) == [1]


def test_parameters_are_machine_readable_and_the_config_reloads(run):
    result, _ = run
    params = yaml.safe_load((result.out_dir / "parameters.yaml").read_text(encoding="utf-8"))
    assert params["ball.tracker"]["gate_px"] == 45.0 and params["video"]["frames_processed"] == N
    cfg = yaml.safe_load((result.out_dir / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["pose"]["weights"] == "yolov8m-pose.pt" and cfg["equipment"]["imgsz"] == 1280
    summary = json.loads((result.out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["players"]["unique_ids"] == 2 and summary["frames"] == N
    assert "BALL" in (result.out_dir / "report.txt").read_text(encoding="utf-8")


def test_the_overlay_video_has_every_frame_and_the_same_size(run):
    result, _ = run
    cap = cv2.VideoCapture(str(result.out_dir / "overlay.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == N
    assert (int(cap.get(3)), int(cap.get(4))) == (W, H)
    cap.release()


# ------------------------------------------------------------------------------- shots, ranges


def test_a_hard_cut_resets_the_trackers(tmp_path):
    video = make_video(tmp_path / "cut.mp4", cut_at=CUT_AT)
    pose = ScriptedPose()
    result = track_clip(
        Config(), options(video, tmp_path / "o", overlay=False), pose, ScriptedBall()
    )
    assert result.summary["shot_cuts"] == [CUT_AT] and pose.resets == 1
    head = read_clip_text(result.out_dir / "tracking.txt")["header"]
    assert head["video"]["shot_cuts"] == CUT_AT
    ball = read_clip_text(result.out_dir / "tracking.txt")["tables"]["ball"]
    ids = {r["track_id"] for r in ball}
    assert len(ids) == 2  # the ball track does not carry across the cut


def test_cut_detection_can_be_switched_off(tmp_path):
    video = make_video(tmp_path / "cut.mp4", cut_at=CUT_AT)
    pose = ScriptedPose()
    res = track_clip(
        Config(),
        options(video, tmp_path / "o", overlay=False, cut_threshold=None),
        pose,
        ScriptedBall(),
    )
    assert res.summary["shot_cuts"] == [] and pose.resets == 0


def test_a_time_range_selects_the_frames_and_keeps_absolute_numbering(video, tmp_path):
    res = track_clip(
        Config(), options(video, tmp_path, overlay=False, start_s=0.5, max_frames=10),
        ScriptedPose(), ScriptedBall(),
    )  # fmt: skip
    rows = read_clip_text(res.out_dir / "tracking.txt")["tables"]["players"]
    assert min(r["frame"] for r in rows) == 15 and max(r["frame"] for r in rows) == 24
    assert res.summary["frames"] == 10
    assert read_clip_text(res.out_dir / "tracking.txt")["header"]["video"]["first_frame"] == 15


def test_people_only_runs_without_a_ball_detector(video, tmp_path, monkeypatch):
    import sportstrack.detection as detection

    monkeypatch.setattr(detection, "YoloPoseTracker", lambda cfg, cid: ScriptedPose())
    res = track_clip(Config(), options(video, tmp_path, overlay=False, track_ball=False))
    tables = read_clip_text(res.out_dir / "tracking.txt")["tables"]
    assert tables["ball"] == [] and tables["ball_candidates"] == []
    assert len(tables["players"]) == 2 * N - 3


def test_unreadable_input_and_empty_ranges_are_explained(video, tmp_path):
    with pytest.raises(ClipError, match="cannot open"):
        track_clip(
            Config(), options(tmp_path / "nope.mp4", tmp_path / "o"), ScriptedPose(), ScriptedBall()
        )
    with pytest.raises(ClipError, match="nothing to track"):
        track_clip(
            Config(), options(video, tmp_path / "o", start_s=60.0), ScriptedPose(), ScriptedBall()
        )


# ------------------------------------------------------------------------------- replay


def test_replaying_earlier_detections_reproduces_the_result_without_the_networks(
    run, video, tmp_path
):
    result, _ = run
    res = track_clip(
        Config(), options(video, tmp_path, detections_from=result.out_dir / "tracking.jsonl")
    )
    first = read_clip_text(result.out_dir / "tracking.txt")["tables"]
    again = read_clip_text(res.out_dir / "tracking.txt")
    assert again["tables"]["players"] == first["players"]
    assert again["tables"]["ball"] == first["ball"]
    head = again["header"]
    assert head["detections"]["replayed_from"] == "tracking.jsonl"
    assert (
        head["players.detector"]["weights"] == "yolov8m-pose.pt"
    )  # as recorded by the original run


def test_replay_lets_the_ball_tracker_be_retuned(run, video, tmp_path):
    from sportstrack.filtering import BallTrackerConfig

    strict = BallTrackerConfig(confirm_hits=6)
    res = track_clip(
        Config(),
        options(video, tmp_path, ball=strict, detections_from=run[0].out_dir / "tracking.jsonl"),
    )
    prim = [
        r for r in read_clip_text(res.out_dir / "tracking.txt")["tables"]["ball"] if r["primary"]
    ]
    assert min(r["frame"] for r in prim) == 5
    assert (
        read_clip_text(res.out_dir / "tracking.txt")["header"]["ball.tracker"]["confirm_hits"] == 6
    )


def test_replay_needs_a_2d_log(tmp_path):
    from sportstrack.export import JsonlExporter, build_metadata

    path = tmp_path / "three_d.jsonl"
    JsonlExporter(path, build_metadata(Config(), ["cam1"], 30.0), mode="3d").close()
    with pytest.raises(ClipError, match="3d log"):
        ReplayDetections(path, "cam1")


# ------------------------------------------------------------------------------- text format


def test_the_text_format_round_trips_and_keeps_notes_out_of_the_header(tmp_path):
    path = tmp_path / "t.txt"
    header = {
        "video": {"fps": 29.97, "name": "a b.mp4", "none": None, "flag": True, "list": [1, 2.5]},
        "ball": {"gate": 45.0},
    }
    tables = {
        "players": (
            ["frame", "id", "x"],
            [{"frame": 0, "id": 3, "x": 1.5}, {"frame": 1, "id": 3, "x": 2.0}],
        ),
        "ball": (["frame", "label"], [{"frame": 0, "label": "sports_ball"}]),
        "empty": (["a"], []),
    }
    write_clip_text(path, header, tables)
    text = path.read_text(encoding="utf-8")
    assert (
        text.startswith("# sportstrack clip tracking")
        and "\n[players]\nframe id x\n0 3 1.5\n" in text
    )
    back = read_clip_text(path)
    assert back["header"]["video"] == {
        "fps": 29.97, "name": "a b.mp4", "none": None, "flag": True, "list": "1, 2.5",
    }  # fmt: skip
    assert back["header"]["ball"] == {"gate": 45}
    assert back["tables"]["players"] == [
        {"frame": 0, "id": 3, "x": 1.5}, {"frame": 1, "id": 3, "x": 2},
    ]  # fmt: skip
    assert back["tables"]["ball"] == [{"frame": 0, "label": "sports_ball"}]
    assert back["tables"]["empty"] == []


def test_a_foreign_file_is_refused(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("hello\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a sportstrack-clip-text"):
        read_clip_text(p)


# ------------------------------------------------------------------------------- command line


def test_cli_track_video_end_to_end(video, tmp_path, monkeypatch, capsys):
    import sportstrack.detection as detection

    monkeypatch.setattr(detection, "YoloPoseTracker", lambda cfg, cid: ScriptedPose())
    monkeypatch.setattr(detection, "YoloEquipmentDetector", lambda cfg, cid: ScriptedBall())
    out = tmp_path / "cli"
    code = main(
        ["track-video", str(video), "--out", str(out), "--no-overlay", "--ball-conf", "0.07",
         "--pose-imgsz", "960", "--ball-confirm", "4", "--max-frames", "20"]
    )  # fmt: skip
    assert code == 0
    assert "outputs in" in capsys.readouterr().out
    head = read_clip_text(out / "tracking.txt")["header"]
    assert head["players.detector"]["imgsz"] == 960
    assert head["ball.detector"]["conf_min"] == pytest.approx(0.07)
    assert head["ball.detector"]["labels"] == "sports ball"
    assert head["ball.tracker"]["confirm_hits"] == 4
    assert head["run"]["command"].startswith("sportstrack ")
    assert not (out / "overlay.mp4").exists()


def test_cli_reports_a_bad_file_without_a_traceback(tmp_path, capsys):
    assert main(["track-video", str(tmp_path / "missing.mp4"), "--out", str(tmp_path / "o")]) == 1
    assert "cannot open video" in capsys.readouterr().err


# ------------------------------------------------------------------------------- reviewer notes


def test_reviewer_notes_travel_with_the_data(video, tmp_path):
    notes = ["frames 5-9: the tracked ball is a flag", "the football is not tracked in this clip"]
    res = track_clip(
        Config(),
        options(video, tmp_path, overlay=False, notes=notes),
        ScriptedPose(),
        ScriptedBall(),
    )
    head = read_clip_text(res.out_dir / "tracking.txt")["header"]
    assert head["notes"] == {"note1": notes[0], "note2": notes[1]}
    assert list(read_clip_text(res.out_dir / "tracking.txt")["header"])[:2] == ["run", "notes"]
    report = (res.out_dir / "report.txt").read_text(encoding="utf-8")
    assert "NOTES (recorded by the reviewer)" in report and "the football is not tracked" in report


def test_without_notes_there_is_no_notes_section(run):
    assert "notes" not in read_clip_text(run[0].out_dir / "tracking.txt")["header"]


def test_a_replay_remembers_how_the_detections_were_made(run, video, tmp_path):
    res = track_clip(
        Config(), options(video, tmp_path, detections_from=run[0].out_dir / "tracking.jsonl")
    )
    det = read_clip_text(res.out_dir / "tracking.txt")["header"]["detections"]
    assert det["original_command"] == "sportstrack track-video play.mp4"
    assert det["original_sportstrack"] and det["original_created_utc"]

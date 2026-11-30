import json
import threading
import time
import urllib.error
import urllib.request

import cv2
import pytest
import yaml

from sportstrack.config import Config
from sportstrack.export import TrackingLog
from sportstrack.live import LiveOptions, LiveSession, LiveStartError
from sportstrack.synthetic import SyntheticScene

from .live_helpers import make_clip, patch_detectors


def _cfg(**live):
    cfg = Config()
    cfg.export.overlays = False
    cfg.live.display = "none"
    cfg.live.startup_timeout_s = 5.0
    for k, v in live.items():
        setattr(cfg.live, k, v)
    return cfg


def _session(tmp_path, cfg=None, **opts):
    msgs: list[str] = []
    opts.setdefault("announce", msgs.append)
    s = LiveSession(cfg or _cfg(), LiveOptions(out_dir=tmp_path, **opts))
    s.messages = msgs
    return s


# ------------------------------------------------------------------------------- demo (3D)


def test_football_demo_tracks_players_officials_teams_and_the_ball(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))  # the pre-rendered play goes here
    session = _session(
        tmp_path / "out", demo=True, demo_scene="football", demo_cameras=4, max_frames=20
    )
    summary = session.run()
    assert session.mode == "3d" and summary.frames == 20
    assert session.cfg.fusion.team_clusters == 3  # offence, defence, officials
    log = TrackingLog(session.out_dir / "tracking.jsonl")
    last = list(log.frames())[-1]
    assert len(last.players) >= 20  # 22 players and 2 officials, in contact
    assert {p.team for p in last.players} <= {0, 1, 2}
    assert any(p.team is not None for p in last.players)
    assert list(
        (tmp_path / "cache" / "sportstrack").glob("football_*.npz")
    )  # second start is instant


def test_unknown_demo_scene_is_refused(tmp_path):
    with pytest.raises(LiveStartError, match="walk or football"):
        _session(tmp_path, demo=True, demo_scene="cricket").run()


def test_demo_3d_session_writes_log_summary_config_and_video(tmp_path):
    session = _session(tmp_path, _cfg(record_overlay=True), demo=True, max_frames=45, csv=True)
    summary = session.run()
    out = session.out_dir
    assert session.mode == "3d" and summary.frames == 45
    assert summary.unique_player_ids == 2

    # the text log: header carries the tracking parameters, every frame is a line, clean end
    log = TrackingLog(out / "tracking.jsonl")
    assert log.mode == "3d" and log.camera_ids == ["cam1", "cam2", "cam3", "cam4"]
    assert log.config["fusion"]["epipolar_max_dist_m"] == 0.5
    assert "calibration" in log.cameras["cam1"]
    frames = list(log.frames())
    assert len(frames) == 45 and frames[-1].players
    assert log.end_record()["frames"] == 45

    # parameters as plain text + summary
    cfg_text = yaml.safe_load((out / "config.yaml").read_text())
    assert cfg_text["live"]["record_overlay"] is True
    summary_json = json.loads((out / "summary.json").read_text())
    assert summary_json["mode"] == "3d" and summary_json["frames"] == 45
    assert (out / "players.csv").exists()

    # annotated recording: mosaic of 4 x (640x360), duration follows wall-clock, not tracker speed
    (video,) = list(out.glob("overlay_*.mp4"))
    cap = cv2.VideoCapture(str(video))
    assert (int(cap.get(3)), int(cap.get(4))) == (1280, 720)
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) >= 30
    assert str(video) in " ".join(session.messages)


def test_demo_2d_mode_logs_per_camera_detections(tmp_path):
    session = _session(tmp_path, demo=True, mode="2d", max_frames=30)
    session.run()
    log = TrackingLog(session.out_dir / "tracking.jsonl")
    assert log.mode == "2d"
    frames = list(log.frames2d())
    assert len(frames) == 30
    cams = frames[10].cameras
    assert set(cams) == {"cam1", "cam2", "cam3", "cam4"}
    assert len(cams["cam1"].people) == 2 and cams["cam1"].people[0].keypoints.shape == (17, 3)
    assert any(o.equipment for o in cams.values())
    with pytest.raises(Exception, match="2d log"):
        list(log.frames())


def test_raw_recording_has_timestamp_sidecars(tmp_path):
    session = _session(
        tmp_path, _cfg(record_raw=True, raw_codec="MJPG"), demo=True, max_frames=40, demo_cameras=2
    )
    session.run()
    out = session.out_dir
    for cam in ("cam1", "cam2"):
        video = out / f"raw_{cam}_001.avi"
        stamps = out / f"raw_{cam}_001.timestamps.txt"
        assert video.exists() and stamps.exists()
        lines = [ln for ln in stamps.read_text().splitlines() if not ln.startswith("#")]
        times = [float(ln.split()[1]) for ln in lines]
        assert times == sorted(times) and len(times) >= 30
        cap = cv2.VideoCapture(str(video))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(times)


def test_session_folder_is_unique_per_run(tmp_path):
    a = _session(tmp_path, demo=True, max_frames=3, demo_cameras=2)
    a.run()
    b = _session(tmp_path, demo=True, max_frames=3, demo_cameras=2)
    b.run()
    assert a.out_dir != b.out_dir and a.out_dir.parent == tmp_path


# ------------------------------------------------------------------------------- browser stream


def _get(url, timeout=3):
    return urllib.request.urlopen(url, timeout=timeout)


def test_http_stream_status_and_recording_toggle(tmp_path):
    session = _session(
        tmp_path, _cfg(display="http", http_port=0), demo=True, demo_cameras=2, demo_players=1
    )
    result = {}
    thread = threading.Thread(target=lambda: result.setdefault("s", session.run()), daemon=True)
    thread.start()
    try:
        deadline = time.time() + 10
        while not session.url and time.time() < deadline:
            time.sleep(0.05)
        assert session.url, "server did not start"

        for _ in range(100):  # wait for the first published frame
            try:
                jpeg = _get(session.url + "snapshot.jpg").read()
                break
            except urllib.error.HTTPError:
                time.sleep(0.1)
        img = cv2.imdecode(__import__("numpy").frombuffer(jpeg, "uint8"), cv2.IMREAD_COLOR)
        assert img.shape[1] == 1280  # two 640-wide tiles side by side

        status = json.loads(_get(session.url + "status.json").read())
        assert status["mode"] == "3d" and status["record_available"] and not status["recording"]
        assert set(status["cameras"]) == {"cam1", "cam2"}

        req = urllib.request.Request(session.url + "record?on=1", method="POST")
        assert json.loads(_get(req).read()) == {"recording": True}
        time.sleep(0.8)
        req = urllib.request.Request(session.url + "record?on=0", method="POST")
        assert json.loads(_get(req).read()) == {"recording": False}
    finally:
        session.stop()
        thread.join(15)
    assert not thread.is_alive()
    assert list(session.out_dir.glob("overlay_001.mp4")), "toggled recording produced a file"
    assert TrackingLog(session.out_dir / "tracking.jsonl").end_record()["closed_cleanly"]


def test_auto_display_falls_back_to_http_without_desktop(tmp_path, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    session = _session(
        tmp_path, _cfg(display="auto", http_port=0), demo=True, max_frames=5, demo_cameras=2
    )
    session.run()
    assert session.url and session.url.startswith("http://localhost:")


def test_explicit_window_without_desktop_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    session = _session(tmp_path, _cfg(display="window"), demo=True, max_frames=5)
    with pytest.raises(LiveStartError, match="--display http"):
        session.run()


# ------------------------------------------------------------------------------- real capture path


def test_file_cameras_run_through_the_real_capture_threads(tmp_path, monkeypatch):
    """CvGrabber + CameraStream threads + sync, with looping video files standing in for cameras."""
    patch_detectors(monkeypatch)
    a = make_clip(tmp_path / "a.mp4", n=20)
    b = make_clip(tmp_path / "b.mp4", n=20)
    cfg = _cfg(files_every_frame=False)  # files as cameras: paced at their frame rate, looped
    session = _session(tmp_path / "out", cfg, devices=[str(a), str(b)], duration_s=2.0)
    summary = session.run()
    assert session.mode == "2d" and summary.frames >= 8  # ~30 fps source, paced in real time
    log = TrackingLog(session.out_dir / "tracking.jsonl")
    assert log.camera_ids == ["a", "b"]
    first = next(log.frames2d())
    assert set(first.cameras) == {"a", "b"} and first.cameras["a"].people[0].local_track_id == 7
    cams = summary.to_dict()
    assert cams["frames"] == summary.frames
    status = session.summary["cameras"]
    assert status["a"]["frames"] > 20 and status["a"]["size"] == [
        320,
        240,
    ]  # looped past EOF (20-frame clip)


def test_video_files_are_tracked_frame_by_frame_by_default(tmp_path, monkeypatch):
    """The same two files, as they are meant to be used: every frame once, and the session is over."""
    patch_detectors(monkeypatch)
    a = make_clip(tmp_path / "a.mp4", n=20)
    b = make_clip(tmp_path / "b.mp4", n=20)
    session = _session(tmp_path / "out", devices=[str(a), str(b)], duration_s=30.0)
    started = time.monotonic()
    session.run()
    assert time.monotonic() - started < 20  # it ended by itself, long before the 30 s it was given
    per = {"a": 0, "b": 0}
    for frame in TrackingLog(session.out_dir / "tracking.jsonl").frames2d():
        for cid in frame.cameras:
            per[cid] += 1
    assert per == {"a": 20, "b": 20}  # every frame of each, no loop
    assert session.summary["cameras"]["a"]["frames"] == 20


def test_dead_camera_fails_fast_with_a_useful_message(tmp_path, monkeypatch):
    patch_detectors(monkeypatch)
    cfg = _cfg(startup_timeout_s=0.6)
    session = _session(tmp_path, cfg, devices=[str(tmp_path / "missing.mp4")])
    with pytest.raises(LiveStartError, match=r"missing.*(cannot open|no frames)|cannot open"):
        session.run()
    # nothing left half-written
    log = TrackingLog(session.out_dir / "tracking.jsonl")
    assert log.end_record() is not None


def test_calibration_resolution_mismatch_is_refused(tmp_path, monkeypatch):
    patch_detectors(monkeypatch)
    scene = SyntheticScene(n_cameras=2, n_frames=10)  # calibrations are for 640x360
    rig = {"cameras": []}
    for cid, cam in scene.cameras.items():
        cam.save(tmp_path / f"{cid}.json")
        make_clip(tmp_path / f"{cid}.mp4", size=(320, 240))  # camera delivers 320x240
        rig["cameras"].append({"id": cid, "device": f"{cid}.mp4", "calibration": f"{cid}.json"})
    (tmp_path / "rig.yaml").write_text(yaml.safe_dump(rig))
    session = _session(tmp_path / "out", rig=tmp_path / "rig.yaml", duration_s=2)
    with pytest.raises(LiveStartError, match="calibration is for 640x360"):
        session.run()


def test_rig_with_calibrations_selects_3d_and_without_selects_2d(tmp_path, monkeypatch):
    patch_detectors(monkeypatch)
    scene = SyntheticScene(n_cameras=2, n_frames=10)
    entries = []
    for cid, cam in scene.cameras.items():
        cam.save(tmp_path / f"{cid}.json")
        make_clip(tmp_path / f"{cid}.mp4", n=30, size=(640, 360))
        entries.append({"id": cid, "device": f"{cid}.mp4", "calibration": f"{cid}.json"})
    (tmp_path / "rig3d.yaml").write_text(yaml.safe_dump({"cameras": entries}))
    for e in entries:
        del e["calibration"]
    (tmp_path / "rig2d.yaml").write_text(yaml.safe_dump({"cameras": entries}))

    s3 = _session(tmp_path / "o3", rig=tmp_path / "rig3d.yaml", duration_s=1.2)
    s3.run()
    assert s3.mode == "3d"
    assert TrackingLog(s3.out_dir / "tracking.jsonl").mode == "3d"

    s2 = _session(tmp_path / "o2", rig=tmp_path / "rig2d.yaml", duration_s=1.2)
    s2.run()
    assert s2.mode == "2d"

    with pytest.raises(LiveStartError, match="mode 3d needs"):
        _session(tmp_path / "o4", rig=tmp_path / "rig2d.yaml", mode="3d").run()


def test_no_cameras_found_message(tmp_path, monkeypatch):
    monkeypatch.setattr("sportstrack.live.session.list_capture_devices", lambda **_: [])
    with pytest.raises(LiveStartError, match="no video capture devices found"):
        _session(tmp_path).run()


def test_unreadable_rig_is_reported(tmp_path):
    (tmp_path / "bad.yaml").write_text("cameras: [{id: a}]")
    with pytest.raises(LiveStartError, match="needs 'id' and 'device'"):
        _session(tmp_path / "o", rig=tmp_path / "bad.yaml").run()


def test_the_football_demo_plays_once_and_holds_its_last_moment():
    from types import SimpleNamespace

    import numpy as np

    from sportstrack.live.virtual import _held_frame, _scene_frame
    from sportstrack.types import CameraFrame

    scene = SimpleNamespace(n_frames=135)
    frame = lambda k: CameraFrame("cam1", 0, 0.0, np.zeros((2, 2, 3), np.uint8), k, 0.0)  # noqa: E731
    assert [_held_frame(scene, frame(k)).index for k in (0, 134, 135, 10_000)] == [0, 134, 134, 134]
    # the walking demo, in contrast, bounces back and forth
    assert [_scene_frame(scene, frame(k)).index for k in (134, 135, 136)] == [134, 133, 132]

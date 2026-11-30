import io
import json
import threading
import time
import zipfile

import cv2
import numpy as np
import pytest

from sportstrack.config import Config
from sportstrack.export import JsonlExporter, build_metadata
from sportstrack.gui import library as lib
from sportstrack.gui.library import (
    SessionLibrary,
    SessionNotFoundError,
    analyze_log,
    hex_color,
    read_frame_at,
)
from sportstrack.live import LiveOptions, LiveSession
from sportstrack.skeleton import KP, NUM_KEYPOINTS
from sportstrack.types import (
    CameraObservations2D,
    EventType,
    FrameResult,
    FrameResult2D,
    InteractionEvent,
    PersonDetection2D,
)

from .conftest import make_equipment, make_player
from .live_helpers import write_rolled_session

FPS = 30.0


# ------------------------------------------------------------------------------- crafted logs


def _player(gid, x, y=0.0, speed=1.5, knee=170.0):
    kp = np.full((NUM_KEYPOINTS, 3), np.nan)
    kp[KP["left_hip"]] = [x, y + 0.1, 1.0]
    kp[KP["right_hip"]] = [x, y - 0.1, 1.0]
    p = make_player(gid, kp)
    vel = np.full((NUM_KEYPOINTS, 3), np.nan)
    vel[KP["left_hip"]] = vel[KP["right_hip"]] = [speed, 0, 0]
    p.keypoint_velocity_mps = vel
    p.joint_angles_deg = {"left_knee": knee, "right_knee": knee}
    return p


def write_log(path, frames, mode="3d", markers=(), close=True):
    w = JsonlExporter(
        path,
        build_metadata(Config(), ["c1", "c2"], FPS),
        mode=mode,
        cameras={"c1": {"device": "d1"}, "c2": {"device": "d2"}},
    )
    for m in markers:
        w.write_marker(m)
    for f in frames:
        w.write(f)
    if close:
        w.close()
    return path


def walk_frames(n=300, speed=1.5, jump_at=None):
    out = []
    for i in range(n):
        t = i / FPS
        x = speed * t + (10.0 if jump_at is not None and i >= jump_at else 0.0)
        events = (
            [InteractionEvent(EventType.STRIKE, i, t, 1, 1, "right_wrist", 0.2, 9.0)]
            if i == 60
            else []
        )
        out.append(
            FrameResult(
                i,
                t,
                [_player(1, x, speed=speed)],
                [make_equipment((x + 1, 0.5, 0.2), (speed, 0, 0))],
                events,
            )
        )
    return out


def test_statistics_match_known_motion(tmp_path):
    path = write_log(tmp_path / "t.jsonl", walk_frames())
    a = analyze_log(path)
    p = a["players"]["1"]
    assert a["mode"] == "3d" and a["frames"] == 300
    assert a["duration_s"] == pytest.approx(299 / FPS, abs=1e-3) and a["fps_est"] == pytest.approx(
        30.0, abs=0.1
    )
    assert p["distance_m"] == pytest.approx(
        1.5 * 299 / FPS, abs=0.35
    )  # 0.2 s sampling quantises the end
    assert p["mean_speed_mps"] == pytest.approx(1.5, abs=1e-3) and p[
        "peak_speed_mps"
    ] == pytest.approx(1.5, abs=1e-3)
    assert (
        p["visible_frames"] == 300
        and p["first_t"] == 0.0
        and p["last_t"] == pytest.approx(299 / FPS, abs=1e-3)
    )
    assert p["angles"]["left_knee"] == [170.0, 170.0] and "left_elbow" not in p["angles"]
    assert p["color"] == hex_color(1) and len(p["color"]) == 7
    assert a["objects"]["1"]["label"] == "sports ball" and a["objects"]["1"][
        "peak_speed_mps"
    ] == pytest.approx(1.5, abs=1e-3)
    assert (
        a["event_counts"] == {"strike": 1}
        and a["events"][0]["t"] == pytest.approx(2.0)
        and a["events"][0]["player"] == 1
    )
    assert (
        a["bounds"]["x"][0] < 0 and a["bounds"]["x"][1] > 1.5 * 299 / FPS * 0.99
    )  # path fits, with padding
    assert "index" in a and "index" not in SessionLibrary.public(a)


def test_series_are_downsampled_but_keep_their_shape(tmp_path):
    path = write_log(tmp_path / "t.jsonl", walk_frames())
    a = analyze_log(path, max_points=50)
    s = a["series"]
    assert len(s["t"]) <= 50 and len(s["players"]["1"]["speed"]) == len(s["t"])
    assert all(
        v == pytest.approx(1.5, abs=1e-3) for v in s["players"]["1"]["speed"] if v is not None
    )
    xs = s["players"]["1"]["x"]
    assert xs == sorted(xs) and xs[-1] > 8  # x grows monotonically, as the player walks
    assert len(s["objects"]["1"]["z"]) == len(s["t"])


def test_a_player_seen_only_part_of_the_time_has_gaps_not_zeros(tmp_path):
    frames = [
        FrameResult(i, i / FPS, [_player(2, i * 0.05)] if 100 <= i < 200 else [])
        for i in range(300)
    ]
    a = analyze_log(write_log(tmp_path / "t.jsonl", frames), max_points=300)
    p = a["players"]["2"]
    assert p["visible_frames"] == 100 and p["first_t"] == pytest.approx(100 / FPS, abs=1e-3)
    speed = a["series"]["players"]["2"]["speed"]
    assert speed[50] is None and speed[299] is None and speed[150] == pytest.approx(1.5, abs=1e-3)


def test_identity_jumps_do_not_count_as_distance(tmp_path):
    a = analyze_log(write_log(tmp_path / "t.jsonl", walk_frames(n=200, speed=1.0, jump_at=100)))
    assert a["players"]["1"]["distance_m"] < 1.0 * 199 / FPS + 0.5  # the 10 m teleport is ignored


def test_empty_log_is_handled(tmp_path):
    a = analyze_log(write_log(tmp_path / "t.jsonl", []))
    assert (
        a["frames"] == 0 and a["players"] == {} and a["series"] == {"t": []} and a["bounds"] is None
    )


def test_2d_logs_are_summarised_per_camera(tmp_path):
    def frame(i):
        kp = np.column_stack(
            [
                np.linspace(10, 30, NUM_KEYPOINTS),
                np.linspace(10, 90, NUM_KEYPOINTS),
                np.full(NUM_KEYPOINTS, 0.9),
            ]
        )
        people = [PersonDetection2D("c1", 5 + (i % 2), np.array([5.0, 5, 40, 100]), 0.9, kp)] * (
            1 + i % 3 // 2
        )
        return FrameResult2D(
            i,
            i / FPS,
            {"c1": CameraObservations2D(people, []), "c2": CameraObservations2D(people[:1], [])},
        )

    a = analyze_log(
        write_log(tmp_path / "t.jsonl", [frame(i) for i in range(60)], mode="2d"), max_points=1000
    )
    assert a["mode"] == "2d" and a["players"] == {} and a["bounds"] is None
    c1 = a["cameras"]["c1"]
    assert (
        c1["frames"] == 60
        and c1["tracks"] == 2
        and c1["max_people"] == 2
        and 1.0 <= c1["mean_people"] <= 2.0
    )
    assert len(a["series"]["cameras"]["c2"]["people"]) == 60


def test_recording_markers_are_reported(tmp_path):
    path = write_log(
        tmp_path / "t.jsonl",
        walk_frames(30),
        markers=[{"kind": "overlay", "file": "overlay_001.mp4", "start_s": 0.4, "fps": 30.0}],
    )
    assert analyze_log(path)["recordings"] == [
        {"kind": "overlay", "file": "overlay_001.mp4", "start_s": 0.4, "fps": 30.0}
    ]


def test_frame_lookup_returns_the_nearest_logged_frame(tmp_path):
    path = write_log(tmp_path / "t.jsonl", walk_frames(100))
    entries = analyze_log(path, index_every=10)["index"]["entries"]
    assert len(entries) == 10 and entries[1][0] == 10
    for t, want in [
        (0.0, 0),
        (1.0, 30),
        (1.0 + 0.4 / FPS, 30),
        (1.0 + 0.6 / FPS, 31),
        (-5, 0),
        (999, 99),
    ]:
        assert read_frame_at(path, entries, t)["frame_index"] == want
    assert read_frame_at(path, [], 1.0) is None


# ------------------------------------------------------------------------------- numerics


def test_block_mean_ignores_nan_and_handles_ragged_ends():
    a = np.array([1, 3, np.nan, np.nan, 5.0, 7, 9])
    out = lib._block_mean(a, 2)
    assert out[:3].tolist() == [2.0, pytest.approx(np.nan, nan_ok=True), 6.0] and out[3] == 9.0
    assert np.isnan(out[1])
    assert lib._block_mean(a, 1).tolist() == pytest.approx(a.tolist(), nan_ok=True)


def test_moving_mean_smooths_spikes_and_keeps_gaps():
    a = np.zeros(21)
    a[10] = 10.0
    sm = lib._moving_mean(a, 5)
    assert sm[10] == pytest.approx(2.0) and sm[8] == pytest.approx(2.0) and sm[5] == 0
    gap = np.array([1.0, np.nan, np.nan, np.nan, np.nan, np.nan, 1.0])
    assert np.isnan(lib._moving_mean(gap, 3)[3])


def test_path_length_ignores_jitter_and_teleports():
    t = np.arange(0, 10, 1 / FPS)
    rng = np.random.default_rng(0)
    x = 1.0 * t + rng.normal(0, 0.004, len(t))  # 1 m/s with 4 mm of jitter
    y = np.zeros_like(t) + rng.normal(0, 0.004, len(t))
    walked = lib._path_length(t, x, y)
    assert walked == pytest.approx(10.0, rel=0.03)  # raw frame-to-frame sums would be ~2x too long
    x2 = x.copy()
    x2[150:] += 50
    assert lib._path_length(t, x2, y) == pytest.approx(10.0, rel=0.05)


# ------------------------------------------------------------------------------- real sessions


@pytest.fixture(scope="module")
def sessions(tmp_path_factory):
    root = tmp_path_factory.mktemp("sessions")
    made = {}
    for name, kwargs in {
        "d3": {"demo_cameras": 3, "demo_players": 2, "mode": "auto"},
        "d2": {"demo_cameras": 2, "demo_players": 1, "mode": "2d"},
    }.items():
        cfg = Config()
        cfg.live.display = "none"
        cfg.live.record_overlay = name == "d3"
        s = LiveSession(
            cfg,
            LiveOptions(
                out_dir=root / name,
                timestamped=False,
                demo=True,
                max_frames=70,
                announce=lambda m: None,
                install_signal_handlers=False,
                **kwargs,
            ),
        )
        s.run()
        made[name] = s
    # library layout: <root>/<session id>/...
    (root / "20261001_100000").mkdir()
    (root / "20261002_100000").mkdir()
    for d, sid in (("d3", "20261001_100000"), ("d2", "20261002_100000")):
        for f in (root / d).iterdir():
            f.rename(root / sid / f.name)
        # make the recorded start time agree with the folder name, as it does for real sessions
        log = root / sid / "tracking.jsonl"
        lines = log.read_text().split("\n")
        header = json.loads(lines[0])
        header["metadata"]["created_utc"] = (
            f"{sid[:4]}-{sid[4:6]}-{sid[6:8]}T{sid[9:11]}:{sid[11:13]}:{sid[13:15]}+00:00"
        )
        lines[0] = json.dumps(header, separators=(",", ":"))
        log.write_text("\n".join(lines))
    return root


@pytest.fixture
def library(sessions, tmp_path):
    return SessionLibrary(sessions, cache=tmp_path / "cache")


def test_listing_is_newest_first_with_useful_fields(library):
    items = library.list_sessions()
    assert [i["id"] for i in items] == ["20261002_100000", "20261001_100000"]  # newest first
    by_id = {i["id"]: i for i in items}
    three, two = by_id["20261001_100000"], by_id["20261002_100000"]
    assert (
        three["mode"] == "3d"
        and three["frames"] == 70
        and three["closed_cleanly"]
        and three["videos"] == ["overlay_001.mp4"]
    )
    assert three["players"] == 2 and three["objects"] == 1 and isinstance(three["events"], int)
    assert (
        three["cameras"] == ["cam1", "cam2", "cam3"]
        and three["size_bytes"] > 10_000
        and three["raw_files"] == 0
    )
    assert (
        two["mode"] == "2d"
        and two["videos"] == []
        and two["players"] is None
        and two["objects"] is None
    )


def test_detail_and_files(library):
    d = library.detail("20261001_100000")
    assert (
        d["cameras"]["cam1"]["calibrated"]
        and d["cameras"]["cam1"]["image_size"] == [640, 360]
        and d["cameras"]["cam1"]["focal_px"] > 100
    )
    assert d["config"]["fusion"]["epipolar_max_dist_m"] == 0.5 and d["live"]["mode"] == "3d"
    assert (
        d["recordings"][0]["file"] == "overlay_001.mp4" and "4a_fuse_players" in d["stage_ms_mean"]
    )
    kinds = {f["name"]: f["kind"] for f in d["files"]}
    assert (
        kinds["tracking.jsonl"] == "log"
        and kinds["overlay_001.mp4"] == "overlay"
        and kinds["summary.json"] == "summary"
        and kinds["config.yaml"] == "config"
    )


def test_real_session_analysis(library):
    res = library.analysis("20261001_100000")
    assert res["status"] == "done"
    a = res["result"]
    assert (
        a["frames"] == 70
        and set(a["players"]) == {"1", "2"}
        and a["recordings"][0]["file"] == "overlay_001.mp4"
    )
    for p in a["players"].values():
        assert (
            0.4 < p["mean_speed_mps"] < 1.2 and p["distance_m"] > 0.8
        )  # the demo players walk ~0.75 m/s
        assert p["angles"]["left_knee"][0] > 120
    assert len(a["series"]["t"]) == 70


def test_analysis_is_cached_on_disk_and_invalidated_by_changes(sessions, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    first = SessionLibrary(sessions, cache=cache)
    assert first.analysis("20261001_100000")["status"] == "done"
    assert len(list(cache.glob("analysis-*.json"))) == 1

    def boom(*a, **k):
        raise AssertionError("must come from the cache")

    monkeypatch.setattr(lib, "analyze_log", boom)
    assert SessionLibrary(sessions, cache=cache).analysis("20261001_100000")["status"] == "done"


def test_analysis_runs_in_the_background_and_reports_errors(sessions, tmp_path, monkeypatch):
    gate = threading.Event()
    real = lib.analyze_log

    def slow(path, **kw):
        gate.wait(5)
        kw["progress"](0.5)
        return real(path, **kw)

    monkeypatch.setattr(lib, "analyze_log", slow)
    library = SessionLibrary(sessions, cache=None)
    r = library.analysis("20261001_100000", wait_s=0)
    assert r["status"] == "running"
    gate.set()
    assert library.analysis("20261001_100000", wait_s=10)["status"] == "done"

    def broken(path, **kw):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(lib, "analyze_log", broken)
    err = SessionLibrary(sessions, cache=None).analysis("20261002_100000", wait_s=10)
    assert err["status"] == "error" and "disk on fire" in err["error"]


def test_frame_lookup_through_the_library(library):
    f = library.frame_at("20261001_100000", 1.0)
    assert f["type"] == "frame" and abs(f["timestamp_s"] - 1.0) < 0.05
    assert {p["global_id"] for p in f["players"]} <= {1, 2}
    f2 = library.frame_at("20261002_100000", 0.5)
    assert f2["type"] == "frame2d" and set(f2["cameras"]) == {"cam1", "cam2"}


def test_video_frames_follow_the_recording_markers(library):
    a = library.analysis("20261001_100000")["result"]
    start = a["recordings"][0]["start_s"]
    jpeg = library.video_frame("20261001_100000", start + 0.5, width=480)
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (270, 480)  # the 1280x720 mosaic, scaled to the requested width
    full = cv2.imdecode(
        np.frombuffer(library.video_frame("20261001_100000", start + 0.5), np.uint8),
        cv2.IMREAD_COLOR,
    )
    assert full.shape[:2] == (720, 1280)  # three 640x360 cameras tiled 2x2
    assert library.video_frame("20261001_100000", start - 2.0) is None  # before the recording
    assert library.video_frame("20261001_100000", start + 600) is None  # after it
    assert library.video_frame("20261002_100000", 0.5) is None  # this session has no video
    # sequential reads (playback) and a seek back both work
    for k in range(5):
        assert library.video_frame("20261001_100000", start + 0.2 + k / 30.0)
    assert library.video_frame("20261001_100000", start + 0.1)


def test_replay_takes_each_picture_from_the_overlay_video_that_was_running(tmp_path):
    """Cameras that connect while recording continue the overlay in a new file, and recording can
    be switched off and on: every picture comes from the file that covers that moment."""
    root = tmp_path / "s"
    marks = write_rolled_session(root / "20261003_100000")
    assert [m["file"] for m in marks] == ["overlay_001.mp4", "overlay_002.mp4", "overlay_003.mp4"]
    library = SessionLibrary(root)
    detail = library.detail("20261003_100000")
    assert detail["videos"] == [m["file"] for m in marks]

    def look(t, **kw):
        """(width, grey) of the picture at ``t`` - the grey to the nearest of the three used."""
        jpeg = library.video_frame("20261003_100000", t, **kw)
        if jpeg is None:
            return None
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        return img.shape[1], min((60, 120, 200), key=lambda g: abs(g - float(img.mean())))

    assert look(-1.0) is None  # before the recording
    assert look(0.3) == (64, 60)  # the first file: one camera
    assert look(1.9) == (64, 200)  # still the first file, which was held up to the cut
    assert look(1.99) == (64, 200)  # within a frame of the cut
    assert look(2.2) == (128, 200)  # the second one, after the second camera connected
    assert look(3.5) == (128, 200)
    assert look(3.8) == (
        128,
        200,
    )  # the last picture is held for a moment past the end of its video
    assert look(4.4) is None  # recording was off
    assert look(5.2) == (128, 120)  # the third file
    assert look(99.0) is None
    # a file can still be asked for by name
    assert look(0.3, name="overlay_002.mp4") is None  # (before that file begins)
    assert look(2.2, name="overlay_002.mp4") == (128, 200)
    # ... and a stranger's file name changes nothing
    assert look(5.2, name="../../etc/passwd") == (128, 120)


def test_a_sources_own_tracking_file_is_listed_and_can_be_downloaded(tmp_path):
    root = tmp_path / "s"
    folder = root / "20261004_100000"
    write_rolled_session(folder)
    (folder / "tracking_c1.jsonl").write_text((folder / "tracking.jsonl").read_text())
    library = SessionLibrary(root)
    kinds = {f["name"]: f["kind"] for f in library.detail("20261004_100000")["files"]}
    assert kinds["tracking.jsonl"] == "log"  # the session's own log is still the log
    assert kinds["tracking_c1.jsonl"] == "source_log"
    assert library.file_path("20261004_100000", "tracking_c1.jsonl").name == "tracking_c1.jsonl"
    assert [s["id"] for s in library.list_sessions()] == ["20261004_100000"]  # still one session


def test_thumbnails(library):
    jpeg = library.thumbnail("20261001_100000", 200)
    assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape[1] == 200
    assert library.thumbnail("20261001_100000", 200) == jpeg  # cached
    assert library.thumbnail("20261002_100000") is None


def test_csv_export(library):
    z = zipfile.ZipFile(io.BytesIO(library.csv_zip("20261001_100000")))
    assert set(z.namelist()) == {"players.csv", "joint_angles.csv", "equipment.csv", "events.csv"}
    assert len(z.read("players.csv").splitlines()) > 100
    z2 = zipfile.ZipFile(io.BytesIO(library.csv_zip("20261002_100000")))
    assert set(z2.namelist()) == {"people2d.csv", "equipment2d.csv"}


# ------------------------------------------------------------------------------- safety + odd sessions


def test_ids_and_file_names_cannot_escape_the_sessions_folder(sessions, tmp_path):
    library = SessionLibrary(sessions)
    for bad in [
        "..",
        "../x",
        "a/b",
        ".hidden",
        "",
        "x" * 200,
        "20261001_100000/../..",
        "ok id",
        None,
        5,
    ]:
        with pytest.raises(SessionNotFoundError):
            library.dir(bad)
    for bad in ["../tracking.jsonl", "a/b", ".env", "", "nope.txt", "tracking.jsonl/", "x" * 300]:
        with pytest.raises(SessionNotFoundError):
            library.file_path("20261001_100000", bad)
    assert library.file_path("20261001_100000", "tracking.jsonl").name == "tracking.jsonl"
    # a symlinked session pointing outside is not followed
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "tracking.jsonl").write_text("{}\n")
    (sessions / "sneaky").symlink_to(outside, target_is_directory=True)
    try:
        assert "sneaky" not in {i["id"] for i in library.list_sessions()}
        with pytest.raises(SessionNotFoundError):
            library.dir("sneaky")
    finally:
        (sessions / "sneaky").unlink()


def test_unreadable_interrupted_and_foreign_sessions(tmp_path):
    root = tmp_path / "s"
    (root / "broken").mkdir(parents=True)
    (root / "broken" / "tracking.jsonl").write_text("this is not a log\n")
    (root / "no_log").mkdir()
    (root / "cut").mkdir()
    write_log(
        root / "cut" / "tracking.jsonl", walk_frames(40), close=False
    )  # killed mid-session: no end record
    library = SessionLibrary(root)
    items = {i["id"]: i for i in library.list_sessions()}
    assert set(items) == {"broken", "cut"}
    assert items["broken"]["broken"] and "first line is not JSON" in items["broken"]["error"]
    assert str(root) not in items["broken"]["error"]  # local paths are not sent to the browser
    assert (
        not items["cut"]["closed_cleanly"]
        and items["cut"]["frames"] is None
        and items["cut"]["mode"] == "3d"
    )
    assert library.detail("broken")["broken"]
    assert (
        library.analysis("cut")["result"]["frames"] == 40
    )  # an interrupted log is still replayable
    assert SessionLibrary(tmp_path / "missing").list_sessions() == []


def test_the_sessions_folder_can_change_at_runtime(sessions, tmp_path):
    current = {"root": tmp_path / "empty"}
    library = SessionLibrary(lambda: current["root"])
    assert library.list_sessions() == []
    current["root"] = sessions
    assert len(library.list_sessions()) == 2
    time.sleep(0)  # (listing re-reads the folder each call)

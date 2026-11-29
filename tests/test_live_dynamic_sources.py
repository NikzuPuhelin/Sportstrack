"""A live session with any number of sources, which can join and leave while it runs."""

import threading

import pytest

from sportstrack.config import Config
from sportstrack.export import TrackingLog
from sportstrack.live import LiveOptions, LiveSession, LiveStartError
from sportstrack.live.sources import SourceInfo

from .live_helpers import FakeCameras, patch_detectors, wait_until


def info(cid, target=None, kind="stream"):
    return SourceInfo(cid, cid, kind, target or f"rtsp://{cid}/x")


class Rig:
    """A session on fake cameras, run on a thread, with what is 'connected' under our control."""

    def __init__(self, tmp_path, monkeypatch, **opts):
        patch_detectors(monkeypatch)
        self.cams = FakeCameras()
        self.cams.install(monkeypatch)
        self.connected: list[SourceInfo] = []
        self.messages: list[str] = []
        cfg = Config()
        cfg.live.display = "none"
        cfg.live.source_poll_s = 0.05
        cfg.live.retire_after_s = 0.5
        cfg.live.stale_after_s = 0.3
        cfg.live.startup_timeout_s = 5.0
        cfg.live.startup_grace_s = 0.2
        cfg.live.reconnect_delay_s = 0.05
        self.cfg = cfg
        opts.setdefault("discover", lambda: list(self.connected))
        self.session = LiveSession(
            cfg,
            LiveOptions(
                out_dir=tmp_path / "out",
                announce=self.messages.append,
                install_signal_handlers=False,
                **opts,
            ),
        )
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            self.session.run()
        except BaseException as exc:  # reported by the test
            self.error = exc

    def start(self):
        self.thread.start()
        assert wait_until(
            lambda: (self.session.hub is not None and self.session.hub.shown) or self.error
        )
        if self.error:
            raise self.error
        return self

    def stop(self):
        self.session.stop()
        self.thread.join(15)
        assert not self.thread.is_alive()
        if self.error:
            raise self.error

    def shown(self):
        """The cameras in the live picture."""
        return sorted(self.session.hub.shown)

    def log(self):
        return TrackingLog(self.session.out_dir / "tracking.jsonl")


@pytest.fixture
def rig(tmp_path, monkeypatch):
    made = []

    def make(**opts):
        r = Rig(tmp_path, monkeypatch, **opts)
        made.append(r)
        return r

    yield make
    for r in made:
        if r.thread.is_alive():
            r.session.stop()
            r.thread.join(15)


# ------------------------------------------------------------------------------- joining and leaving


def test_a_source_can_be_added_to_a_running_session(rig):
    r = rig(sources={"door": "rtsp://door/live"})
    r.cams.plug("rtsp://door/live", "rtsp://yard/live")
    r.start()
    assert r.shown() == ["door"]
    r.session.add_source("yard", "rtsp://yard/live")
    assert wait_until(lambda: r.shown() == ["door", "yard"])
    r.stop()
    log = r.log()
    assert log.camera_ids == ["door", "yard"]
    assert [(e["event"], e["id"]) for e in log.camera_events()] == [("added", "yard")]
    seen = {cid for fr in log.frames2d() for cid in fr.cameras}
    assert seen == {"door", "yard"}  # the new camera was tracked and logged
    assert any("source connected: yard" in m for m in r.messages)


def test_a_source_can_be_removed_and_is_not_taken_back_by_following(rig):
    r = rig(sources={"a": "rtsp://a/x"}, follow=True)
    r.cams.plug("rtsp://a/x", "rtsp://b/x")
    r.connected = [info("a")]
    r.start()
    r.connected = [info("a"), info("b")]  # b connects: taken in by itself
    assert wait_until(lambda: r.shown() == ["a", "b"])
    assert r.session.remove_source("b") is True
    assert wait_until(lambda: r.shown() == ["a"])
    assert r.session.remove_source("b") is False  # no longer part of the session
    r.cams.unplug("rtsp://b/x")
    r.cams.plug("rtsp://b/x")  # it is still connected ...
    import time

    time.sleep(0.4)
    assert r.shown() == ["a"]  # ... but somebody removed it: it stays out
    r.session.add_source("b", "rtsp://b/x")  # until somebody asks for it again
    assert wait_until(lambda: r.shown() == ["a", "b"])
    r.stop()
    events = [(e["event"], e["id"]) for e in r.log().camera_events()]
    assert events == [("added", "b"), ("removed", "b"), ("added", "b")]


def test_following_takes_in_what_connects_but_not_what_was_connected_and_not_chosen(rig):
    r = rig(sources={"a": "rtsp://a/x"}, follow=True)
    r.cams.plug("rtsp://a/x", "rtsp://b/x", "rtsp://c/x")
    r.connected = [info("a"), info("b")]  # b was there at the start, not chosen
    r.start()
    import time

    time.sleep(0.4)
    assert r.shown() == ["a"]  # b stays out
    r.connected = [info("a"), info("b"), info("c")]  # c is new: it joins
    assert wait_until(lambda: r.shown() == ["a", "c"])
    assert [s.id for s in r.session.available_sources()] == ["b"]  # offered, not forced on us
    r.stop()


def test_everything_connected_is_tracked_when_no_source_is_chosen_and_new_ones_join(rig):
    r = rig()  # the default: all that is connected, following
    r.cams.plug("rtsp://a/x", "rtsp://b/x")
    r.connected = [info("a")]
    r.start()
    assert r.shown() == ["a"]
    r.connected = [info("a"), info("b")]
    assert wait_until(lambda: r.shown() == ["a", "b"])
    r.stop()


def test_a_source_that_has_gone_for_good_is_let_go_of_and_welcome_back(rig):
    r = rig(sources={"a": "rtsp://a/x"}, follow=True)
    r.cams.plug("rtsp://a/x", "rtsp://b/x")
    r.connected = [info("a")]
    r.start()
    r.connected = [info("a"), info("b")]  # b connects after the start and is taken in
    assert wait_until(lambda: r.shown() == ["a", "b"])
    r.cams.unplug("rtsp://b/x")
    r.connected = [info("a")]  # b is unplugged: not listed, and nothing arrives
    assert wait_until(lambda: r.shown() == ["a"], timeout=3)  # not shown within moments ...
    assert wait_until(lambda: "b" not in r.session.source_ids(), timeout=5)  # ... let go of later
    r.cams.plug("rtsp://b/x")
    r.connected = [info("a"), info("b")]  # plugged back in
    assert wait_until(lambda: r.shown() == ["a", "b"])
    r.stop()
    gone = [e["event"] for e in r.log().camera_events() if e["id"] == "b"]
    assert gone == ["added", "gone", "added"]


def test_only_connected_cameras_are_reported(rig):
    r = rig(sources={"a": "rtsp://a/x", "b": "rtsp://b/x"})
    r.cams.plug("rtsp://a/x", "rtsp://b/x")
    r.start()
    assert wait_until(lambda: r.shown() == ["a", "b"])
    r.cams.unplug("rtsp://b/x")  # b stops delivering (a static session keeps trying to reconnect)
    assert wait_until(lambda: r.shown() == ["a"], timeout=3)
    assert r.session.source_ids() == ["a", "b"]  # still part of the session, just not shown
    assert r.session.hub.shown == ["a"]  # and not in the picture either
    assert all(c["status"] == "online" for c in r.session.camera_status().values())
    r.cams.plug("rtsp://b/x")
    assert wait_until(lambda: r.shown() == ["a", "b"], timeout=6)  # it returns by itself
    r.stop()


# ------------------------------------------------------------------------------- recording


def test_a_source_that_joins_during_a_raw_recording_is_recorded_from_then_on(rig):
    r = rig(sources={"a": "rtsp://a/x"})
    r.cfg.live.record_raw = True
    r.cams.plug("rtsp://a/x", "rtsp://b/x")
    r.start()
    assert r.session.set_recording(True) is True
    r.session.add_source("b", "rtsp://b/x")
    assert wait_until(lambda: r.shown() == ["a", "b"])
    import time

    time.sleep(0.3)
    r.session.remove_source("b")  # leaves mid-recording: its take is finished and kept
    time.sleep(0.2)
    r.stop()
    files = sorted(p.name for p in r.session.out_dir.glob("raw_*.avi"))
    assert files == ["raw_a_001.avi", "raw_b_001.avi"]
    assert (r.session.out_dir / "raw_b_001.timestamps.txt").stat().st_size > 50
    assert (
        sorted(f.rsplit("/", 1)[-1] for f in r.session.controller.files() if "raw_" in f) == files
    )


def test_the_overlay_video_follows_the_picture_when_a_camera_joins(rig):
    r = rig(sources={"a": "rtsp://a/x"})
    r.cams.plug("rtsp://a/x", "rtsp://b/x")
    r.start()
    r.session.set_recording(True)
    import time

    time.sleep(0.6)
    r.session.add_source("b", "rtsp://b/x")  # the picture becomes twice as wide ...
    assert wait_until(lambda: r.shown() == ["a", "b"])
    time.sleep(1.8)  # ... and stays so: a new file takes over
    r.stop()
    videos = sorted(p.name for p in r.session.out_dir.glob("overlay_*"))
    assert videos == ["overlay_001.mp4", "overlay_002.mp4"]
    marks = [m for m in r.log().recordings() if m["kind"] == "overlay"]
    assert [m["file"] for m in marks] == videos and marks[1]["start_s"] > marks[0]["start_s"]


# ------------------------------------------------------------------------------- many sources


def test_any_number_of_sources_can_be_tracked_and_the_picture_stays_within_its_limit(rig):
    n = 40
    targets = {f"c{i}": f"rtsp://host{i}/live" for i in range(n)}
    r = rig(sources=targets)
    r.cams.fps = 120.0
    r.cams.plug(*targets.values())
    r.cfg.live.mosaic_max_width = 1280
    r.cfg.live.mosaic_tile_width = 640
    pictures = []
    r.session.opts.frame_sinks.append(pictures.append)
    r.start()
    assert wait_until(lambda: len(r.shown()) == n, timeout=10)
    assert wait_until(
        lambda: pictures and r.session.hub.shown == sorted(targets, key=lambda c: int(c[1:])), 10
    )
    r.stop()
    widest = max(p.shape[1] for p in pictures)
    assert widest <= 1280  # forty cameras, and the picture never grew beyond its limit
    seen = {cid for fr in r.log().frames2d() for cid in fr.cameras}
    assert len(seen) == n and r.log().camera_ids == sorted(targets, key=lambda c: int(c[1:]))


def test_a_session_may_wait_for_slow_sources_instead_of_holding_everything_up(rig):
    r = rig(sources={"a": "rtsp://a/x", "slow": "rtsp://slow/x"})
    r.cams.plug("rtsp://a/x")  # slow is not there yet
    r.start()  # the session starts as soon as the first camera delivers (+ a short grace)
    assert r.shown() == ["a"]
    r.cams.plug("rtsp://slow/x")
    assert wait_until(lambda: r.shown() == ["a", "slow"], timeout=6)  # joins when it arrives
    r.stop()


# ------------------------------------------------------------------------------- limits


def test_changes_before_the_session_runs_are_refused(tmp_path, monkeypatch):
    patch_detectors(monkeypatch)
    session = LiveSession(Config(), LiveOptions(out_dir=tmp_path))
    with pytest.raises(RuntimeError, match="not running"):
        session.add_source("a", "rtsp://a/x")
    with pytest.raises(RuntimeError, match="not running"):
        session.remove_source("a")
    assert session.camera_status() == {} and session.available_sources() == []


def test_the_demo_cannot_have_sources_added(tmp_path):
    cfg = Config()
    cfg.live.display = "none"
    session = LiveSession(
        cfg,
        LiveOptions(
            out_dir=tmp_path,
            demo=True,
            demo_cameras=2,
            mode="2d",
            max_frames=12,
            install_signal_handlers=False,
            announce=lambda m: None,
        ),
    )
    errors = []
    session.opts.on_result = lambda res: errors.append(_try_add(session)) if not errors else None
    session.run()
    assert errors and "fixed set of cameras" in errors[0]


def _try_add(session):
    try:
        session.add_source("x", "rtsp://x/y")
    except (ValueError, RuntimeError) as exc:
        return str(exc)
    return "added"


def test_with_nothing_connected_and_nothing_chosen_the_session_says_so(tmp_path, monkeypatch):
    patch_detectors(monkeypatch)
    session = LiveSession(
        Config(), LiveOptions(out_dir=tmp_path, discover=lambda: [], install_signal_handlers=False)
    )
    with pytest.raises(LiveStartError, match="no video capture devices found"):
        session.run()


def test_the_log_header_hides_credentials(rig):
    r = rig(sources={"cam": "rtsp://admin:hunter2@10.0.0.5/live"})
    r.cams.plug("rtsp://admin:hunter2@10.0.0.5/live")
    r.start()
    status = r.session.camera_status()
    assert "hunter2" not in str(status)
    r.stop()
    text = (r.session.out_dir / "tracking.jsonl").read_text(encoding="utf-8")
    summary = (r.session.out_dir / "summary.json").read_text(encoding="utf-8")
    assert "hunter2" not in text and "hunter2" not in summary and "***@10.0.0.5" in text


# ------------------------------------------------------------------------------- tracking files per source


def test_every_source_writes_its_own_tracking_file_by_default(rig):
    r = rig(sources={"door": "rtsp://door/live"})
    r.cams.plug("rtsp://door/live", "rtsp://yard/live")
    r.start()
    assert r.shown() == ["door"]
    r.session.add_source("yard", "rtsp://yard/live")  # a source that joins later has one too
    assert wait_until(lambda: r.shown() == ["door", "yard"])
    assert wait_until(lambda: (r.session.out_dir / "tracking_yard.jsonl").exists())
    r.stop()
    out = r.session.out_dir
    assert sorted(p.name for p in out.glob("tracking_*.jsonl")) == [
        "tracking_door.jsonl",
        "tracking_yard.jsonl",
    ]
    combined = list(r.log().frames2d())
    for cid in ("door", "yard"):
        log = TrackingLog(out / f"tracking_{cid}.jsonl")
        mine = list(log.frames2d())
        assert mine and all(list(f.cameras) == [cid] for f in mine)
        # the same detections as in the session's own log, frame for frame
        in_session = [f for f in combined if cid in f.cameras]
        assert [f.set_index for f in mine] == [f.frame_index for f in in_session]
        # each stamped with the time its own picture was taken, which is never after the set's time
        assert all(m.timestamp <= s.timestamp + 1e-6 for m, s in zip(mine, in_session, strict=True))
        assert [m.timestamp for m in mine] == sorted(m.timestamp for m in mine)
        assert log.end_record()["closed_cleanly"] is True
    summary = r.session.summary
    assert summary["tracking_files"] == {
        "door": ["tracking_door.jsonl"],
        "yard": ["tracking_yard.jsonl"],
    }
    assert summary["cameras"]["yard"]["tracking_file"] == "tracking_yard.jsonl"
    assert any("tracking files: 2" in m for m in r.messages)


def test_a_source_that_is_let_go_has_its_file_completed_at_once(rig):
    r = rig(sources={"a": "rtsp://a/x", "b": "rtsp://b/x"})
    r.cams.plug("rtsp://a/x", "rtsp://b/x")
    r.start()
    assert wait_until(lambda: r.shown() == ["a", "b"])
    assert r.session.remove_source("b")
    b = r.session.out_dir / "tracking_b.jsonl"
    assert wait_until(
        lambda: b.exists() and TrackingLog(b).end_record() is not None
    )  # while running
    assert TrackingLog(b).end_record()["closed_cleanly"] is True
    assert TrackingLog(r.session.out_dir / "tracking_a.jsonl").end_record() is None  # a goes on
    r.stop()


def test_source_files_can_be_switched_off(rig):
    r = rig(sources={"a": "rtsp://a/x"})
    r.cfg.live.source_logs = False
    r.cams.plug("rtsp://a/x")
    r.start()
    assert wait_until(lambda: r.shown() == ["a"])
    r.stop()
    assert not list(r.session.out_dir.glob("tracking_*.jsonl"))
    assert (r.session.out_dir / "tracking.jsonl").exists()  # the session's own log always is
    assert "tracking_files" in r.session.summary and r.session.summary["tracking_files"] == {}

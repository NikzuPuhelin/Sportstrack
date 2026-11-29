"""A video file is tracked frame by frame: every frame, in the video's own time, once through."""

import threading
import time

import numpy as np
import pytest

from sportstrack.config import Config
from sportstrack.export import TrackingLog
from sportstrack.live import (
    CameraStream,
    CaptureSettings,
    LiveCapture,
    LiveFrameSource,
    LiveOptions,
    LiveSession,
    SourceSpec,
)
from sportstrack.live.devices import is_file_source

from .live_helpers import make_clip, patch_detectors, wait_until


class ClipGrabber:
    """A file: ``n`` different frames, then nothing (the end of the file)."""

    def __init__(self, n=20, fps=30.0, size=(16, 12)):
        self.n, self.fps, self.size, self.i = n, fps, size, 0
        self.opened = 0

    def open(self):
        self.opened += 1

    def read(self):
        if self.i >= self.n:
            return None
        self.i += 1
        return np.full((self.size[1], self.size[0], 3), self.i, np.uint8)  # frame k holds k

    def close(self):
        pass


def stream(cid="clip", n=20, fps=30.0, buffer=4, lossless=True):
    s = CaptureSettings(
        buffer_frames=buffer, lossless=lossless, loop_files=False, realtime_files=False
    )
    grabbers = []

    def make():
        g = ClipGrabber(n, fps)
        grabbers.append(g)
        return g

    return CameraStream(cid, make, s), grabbers


def take_all(source, limit=10.0):
    got, t0 = [], time.monotonic()
    for synced in source:
        got.append(synced)
        if time.monotonic() - t0 > limit:
            break
    return got


# ------------------------------------------------------------------------------- the stream


def test_a_slow_consumer_still_gets_every_frame_in_order_and_the_reader_waits_for_it():
    s, grabbers = stream(n=25, buffer=4)
    s.start()
    seen = []
    deadline = time.monotonic() + 10
    while len(seen) < 25 and time.monotonic() < deadline:
        time.sleep(0.01)  # slower than the reader could ever be
        assert s.pending <= 3  # (never more than the buffer holds: nothing is pushed out of it)
        snap = s.next_unconsumed()
        if snap is not None:
            seen.append(int(snap.image[0, 0, 0]))
            s.consume(snap.index)
    s.stop()
    assert seen == list(range(1, 26))  # every frame, once, in order
    assert (
        s.finished and s.status == s.STOPPED and grabbers[0].opened == 1
    )  # the file was not reopened


def test_the_frames_of_a_file_are_stamped_with_the_videos_own_time():
    s, _ = stream(n=12, fps=25.0, buffer=16)
    s.start()
    assert wait_until(lambda: s.ended)
    stamps = []
    while (snap := s.next_unconsumed()) is not None:
        stamps.append(snap.timestamp)
        s.consume(snap.index)
    s.stop()
    assert len(stamps) == 12
    assert np.diff(stamps) == pytest.approx(1 / 25.0)  # the video's rate, however fast it was read
    assert s.fps == pytest.approx(25.0, rel=0.05)


def test_a_file_that_ends_is_finished_only_when_its_last_frame_has_been_taken():
    s, _ = stream(n=3, buffer=8)
    s.start()
    assert wait_until(lambda: s.ended and s.status == s.ENDED)
    assert not s.finished and s.pending == 3
    for _ in range(3):
        snap = s.next_unconsumed()
        s.consume(snap.index)
    assert s.finished and s.next_unconsumed() is None
    s.stop()


def test_a_camera_is_not_affected_by_any_of_this():
    s, _ = stream(lossless=False, n=1000)
    s.start()
    assert wait_until(lambda: s.latest() is not None)
    assert not s.lossless and not s.finished and s.pending > 0  # (it just keeps reading)
    s.stop()


# ------------------------------------------------------------------------------- the frame source


def source_of(*streams, **kw):
    cap = LiveCapture({s.camera_id: s for s in streams}, allow_empty=True)
    cap.start()
    return LiveFrameSource(cap, min_cameras=1, aligned=False, **kw), cap


def test_the_frame_source_hands_out_every_frame_and_ends_when_the_file_is_done():
    s, _ = stream(n=30)
    source, cap = source_of(s)
    sets = take_all(source)
    cap.stop()
    assert [int(x.frames["clip"].image[0, 0, 0]) for x in sets] == list(range(1, 31))
    assert [x.index for x in sets] == list(range(30))
    t = [x.frames["clip"].timestamp for x in sets]
    assert np.diff(t) == pytest.approx(1 / 30.0)  # the video's time, not how fast it was tracked


def test_a_fast_file_is_not_thinned_out_by_the_cap_on_live_frame_rates():
    s, _ = stream(
        n=40, fps=120.0
    )  # 8 ms between frames: a live feed would be capped to 30 sets a second
    source, cap = source_of(s, target_fps=30.0)
    sets = take_all(source)
    cap.stop()
    assert len(sets) == 40


def test_files_of_different_lengths_each_get_all_their_frames_and_the_end_waits_for_the_longer():
    a, _ = stream("a", n=10)
    b, _ = stream("b", n=25)
    source, cap = source_of(a, b)
    sets = take_all(source)
    cap.stop()
    per: dict[str, list[int]] = {"a": [], "b": []}
    for x in sets:
        for cid, f in x.frames.items():
            per[cid].append(int(f.image[0, 0, 0]))
    assert per == {"a": list(range(1, 11)), "b": list(range(1, 26))}  # all of each, in order
    assert 25 <= len(sets) <= 35  # the short one is done, the long one goes on alone


def test_a_camera_next_to_a_file_keeps_the_session_open():
    clip, _ = stream("clip", n=5)

    class Live:
        fps, size = 200.0, (16, 12)

        def open(self):
            pass

        def read(self):
            time.sleep(0.005)
            return np.zeros((12, 16, 3), np.uint8)

        def close(self):
            pass

    cam = CameraStream("cam", Live, CaptureSettings(buffer_frames=4))
    source, cap = source_of(clip, cam)
    seen = []
    done = threading.Event()

    def run():
        for synced in source:
            seen.append(sorted(synced.frames))
        done.set()

    threading.Thread(target=run, daemon=True).start()
    assert wait_until(lambda: len(seen) > 20)  # the file is long done, the camera goes on
    assert not done.is_set() and not source.all_finished()
    assert sum("clip" in s for s in seen) == 5  # all five frames of the file, no more
    source.stop_event.set()
    assert wait_until(done.is_set)
    cap.stop()


def test_only_files_are_read_frame_by_frame():
    assert is_file_source(SourceSpec("/videos/game.mp4", False))
    assert not is_file_source(SourceSpec("rtsp://cam/x", False))
    assert not is_file_source(SourceSpec("/dev/video0", True))


# ------------------------------------------------------------------------------- the session


def session(tmp_path, monkeypatch, sources, **cfg):
    patch_detectors(monkeypatch)  # fake detectors; the files are read by the real OpenCV grabber
    config = Config()
    config.live.display = "none"
    config.live.startup_timeout_s = 5.0
    for k, v in cfg.items():
        setattr(config.live, k, v)
    return LiveSession(
        config,
        LiveOptions(
            sources=sources,
            follow=False,
            out_dir=tmp_path / "out",
            announce=lambda m: None,
            install_signal_handlers=False,
        ),
    )


def test_every_frame_of_a_video_is_tracked_and_the_session_ends_by_itself(tmp_path, monkeypatch):
    clip = make_clip(tmp_path / "game.mp4", n=45, fps=30.0)
    s = session(tmp_path, monkeypatch, {"game": str(clip)})
    done = threading.Event()
    t = threading.Thread(target=lambda: (s.run(), done.set()), daemon=True)
    t.start()
    assert done.wait(60), "the session should end when the file has been tracked"
    log = TrackingLog(s.out_dir / "tracking.jsonl")
    frames = list(log.frames2d())
    assert len(frames) == 45 and all(list(f.cameras) == ["game"] for f in frames)  # not one dropped
    assert log.end_record()["closed_cleanly"] is True
    # its own tracking file: the same 45 frames, in the video's time
    mine = list(TrackingLog(s.out_dir / "tracking_game.jsonl").frames2d())
    assert [f.frame_index for f in mine] == list(range(45))
    assert np.diff([f.timestamp for f in mine]) == pytest.approx(1 / 30.0, abs=1e-3)
    assert s.summary["frames"] == 45
    assert not list(s.out_dir.glob("raw_*"))  # (a file read frame by frame is not recorded again)


def test_a_file_can_still_stand_in_for_a_camera(tmp_path, monkeypatch):
    clip = make_clip(tmp_path / "game.mp4", n=20, fps=30.0)
    s = session(tmp_path, monkeypatch, {"game": str(clip)}, files_every_frame=False)
    s.opts.duration_s = 2.5
    summary = s.run()
    frames = list(TrackingLog(s.out_dir / "tracking.jsonl").frames2d())
    assert 20 < len(frames) <= 80 and summary.frames == len(
        frames
    )  # it looped: more than the 20 frames


def test_two_videos_are_tracked_to_their_ends_and_leave_a_file_each(tmp_path, monkeypatch):
    a = make_clip(tmp_path / "a.mp4", n=12)
    b = make_clip(tmp_path / "b.mp4", n=30)
    s = session(tmp_path, monkeypatch, {"a": str(a), "b": str(b)})
    done = threading.Event()
    threading.Thread(target=lambda: (s.run(), done.set()), daemon=True).start()
    assert done.wait(60)
    counts = {
        cid: len(list(TrackingLog(s.out_dir / f"tracking_{cid}.jsonl").frames2d())) for cid in "ab"
    }
    assert counts == {"a": 12, "b": 30}
    assert s.summary["tracking_files"] == {"a": ["tracking_a.jsonl"], "b": ["tracking_b.jsonl"]}

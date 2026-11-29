import threading
import time

import numpy as np
import pytest

from sportstrack.live import (
    CameraStream,
    CaptureOpenError,
    CaptureSettings,
    CvGrabber,
    LiveCapture,
    SourceSpec,
    probe_source,
)

from .live_helpers import FakeGrabber, make_clip

IMG = np.zeros((4, 4, 3), np.uint8)


def _wait(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_ring_buffer_latest_nearest_and_counters():
    s = CameraStream("a", FakeGrabber, CaptureSettings(buffer_frames=4))
    assert s.latest() is None and s.nearest(1.0) is None
    for i in range(6):
        s.push(IMG, timestamp=10.0 + i * 0.1)
    assert s.latest().index == 5 and s.frames_captured == 6
    assert s.nearest(10.31).index == 3  # frame at 10.3
    assert s.nearest(0.0).index == 2  # oldest still buffered (maxlen 4 keeps 2..5)
    assert s.fps == pytest.approx(10.0, rel=0.05)
    assert s.status == "online"


def test_latency_compensation_shifts_timestamps():
    s = CameraStream("a", FakeGrabber, latency_s=0.05)
    assert s.push(IMG, timestamp=1.0).timestamp == pytest.approx(0.95)


def test_listener_errors_do_not_stop_capture(caplog):
    s = CameraStream("a", FakeGrabber)
    seen = []
    s.add_listener(lambda cid, snap: 1 / 0)
    s.add_listener(lambda cid, snap: seen.append(snap.index))
    s.push(IMG, 1.0)
    s.push(IMG, 1.1)
    assert seen == [0, 1] and "listener failed" in caplog.text


def test_thread_captures_and_stops_cleanly():
    s = CameraStream("a", lambda: FakeGrabber(fps=100))
    s.start()
    assert _wait(lambda: s.frames_captured >= 10)
    s.stop()
    n = s.frames_captured
    time.sleep(0.1)
    assert s.frames_captured == n and s.status == "stopped"
    assert s.size == (64, 48)


def test_failed_reads_trigger_a_reopen_and_capture_resumes():
    made: list[FakeGrabber] = []

    def factory():
        g = FakeGrabber(fps=200, fail_reads=5 if not made else 0)
        made.append(g)
        return g

    settings = CaptureSettings(max_read_failures=3, reconnect_delay_s=0.05)
    s = CameraStream("a", factory, settings)
    s.start()
    assert _wait(lambda: s.frames_captured >= 5)
    s.stop()
    assert s.reconnects >= 1 and len(made) >= 2
    assert made[0].closed >= 1  # the broken handle was released before re-opening


def test_open_failures_are_retried_with_the_reason_recorded():
    g = FakeGrabber(fps=200, fail_open=2)
    s = CameraStream("a", lambda: g, CaptureSettings(reconnect_delay_s=0.05))
    s.start()
    assert _wait(lambda: s.status == "online")
    s.stop()
    assert g.opened == 1
    assert s.last_error is None  # cleared after a successful open


def test_unreachable_camera_reports_offline_and_error():
    s = CameraStream(
        "a", lambda: FakeGrabber(fail_open=10**6), CaptureSettings(reconnect_delay_s=0.05)
    )
    s.start()
    assert _wait(lambda: s.last_error is not None)
    assert s.status == "offline" and "device busy" in s.last_error
    s.stop()


def test_live_capture_wakes_waiters_on_any_camera_and_reports_status():
    cap = LiveCapture(
        {
            "a": CameraStream("a", lambda: FakeGrabber(fps=50)),
            "b": CameraStream("b", lambda: FakeGrabber(fps=25)),
        }
    )
    woke = threading.Event()

    def waiter():
        cap.wait(5.0)
        woke.set()

    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.05)
    cap.start()
    assert woke.wait(3.0)
    t.join()
    assert _wait(lambda: all(s.frames_captured > 3 for s in cap.streams.values()))
    cap.stop()
    st = cap.status()
    assert set(st) == {"a", "b"} and st["a"]["frames"] > 3 and st["a"]["status"] == "stopped"


def test_live_capture_needs_cameras():
    with pytest.raises(ValueError):
        LiveCapture({})


# --------------------------------------------------------------------------- OpenCV grabber


def test_cv_grabber_reads_loops_and_reports_properties(tmp_path):
    clip = make_clip(tmp_path / "c.mp4", n=10)
    g = CvGrabber(
        SourceSpec(str(clip), False), CaptureSettings(loop_files=True, realtime_files=False)
    )
    g.open()
    assert g.size == (320, 240) and g.fps == pytest.approx(30.0)
    frames = [g.read() for _ in range(25)]  # 10-frame file: must wrap around
    assert all(f is not None and f.shape == (240, 320, 3) for f in frames)
    g.close()
    assert g.read() is None


def test_cv_grabber_without_loop_ends_at_eof(tmp_path):
    clip = make_clip(tmp_path / "c.mp4", n=5)
    g = CvGrabber(
        SourceSpec(str(clip), False), CaptureSettings(loop_files=False, realtime_files=False)
    )
    g.open()
    got = [g.read() for _ in range(8)]
    assert sum(f is not None for f in got) == 5 and got[-1] is None
    g.close()


def test_cv_grabber_paces_files_in_real_time(tmp_path):
    clip = make_clip(tmp_path / "c.mp4", n=30)
    g = CvGrabber(
        SourceSpec(str(clip), False), CaptureSettings(loop_files=True, realtime_files=True)
    )
    g.open()
    t0 = time.monotonic()
    for _ in range(15):
        g.read()
    assert 0.35 < time.monotonic() - t0 < 4.0  # 15 frames at 30 fps ~ 0.5 s (never faster)
    g.close()


def test_cv_grabber_missing_source(tmp_path):
    with pytest.raises(CaptureOpenError, match="cannot open"):
        CvGrabber(SourceSpec(str(tmp_path / "nope.mp4"), False)).open()


def test_an_unreachable_stream_never_leaks_its_password(caplog):
    spec = SourceSpec(
        "rtsp://admin:hunter2@127.0.0.1:9/live?token=s3cr3t", False
    )  # nothing listens
    with pytest.raises(CaptureOpenError) as err:
        CvGrabber(spec, CaptureSettings(open_timeout_s=2.0)).open()
    assert "hunter2" not in str(err.value) and "s3cr3t" not in str(err.value)
    assert "127.0.0.1:9/live" in str(err.value)
    # ... nor does the capture thread that keeps trying say it in the log
    stream = CameraStream("gate", spec, CaptureSettings(open_timeout_s=2.0))
    with caplog.at_level("DEBUG"):
        stream.start()
        assert _wait(lambda: stream.last_error is not None, 10.0)
        stream.stop()
    assert "hunter2" not in caplog.text and "s3cr3t" not in caplog.text
    assert "hunter2" not in repr(stream.last_error) and "hunter2" not in repr(spec)


class _BufferedStream:
    """A ``cv2.VideoCapture`` that behaves like FFmpeg right after opening a network stream: the
    frames it read ahead while probing come back at once, then one every 30 ms."""

    def __init__(self, *args, backlog=20, period=0.03):
        self.n, self.backlog, self.period = 0, backlog, period

    def isOpened(self):
        return True

    def get(self, prop):
        return 30.0 if prop == 5 else 64.0  # frame rate / size

    def set(self, *args):
        return True

    def read(self):
        if self.n >= self.backlog:
            time.sleep(self.period)  # waits for the network, like a live frame
        self.n += 1
        return True, np.full((4, 4, 3), self.n, np.uint8)

    def release(self):
        pass


def test_the_backlog_ffmpeg_reads_ahead_when_opening_a_stream_is_dropped(monkeypatch):
    import cv2

    monkeypatch.setattr(cv2, "VideoCapture", _BufferedStream)
    stream = CvGrabber(SourceSpec("rtsp://127.0.0.1/live", False))
    stream.open()
    first = stream.read()
    # the 20 buffered frames are skipped, and so are the first two that had to be waited for (one slow
    # read can be a busy CPU): the stream counts as live from the third
    assert int(first[0, 0, 0]) == 23
    t0 = time.monotonic()
    assert int(stream.read()[0, 0, 0]) == 24 and time.monotonic() - t0 > 0.02
    stream.close()


def test_one_slow_read_in_the_backlog_does_not_end_the_drop(monkeypatch):
    import cv2

    class Busy(_BufferedStream):  # the CPU was busy for one read in the middle of the backlog
        def read(self):
            if self.n == 5:
                time.sleep(0.05)
            ok, frame = super().read()
            return ok, frame

    monkeypatch.setattr(cv2, "VideoCapture", Busy)
    stream = CvGrabber(SourceSpec("http://127.0.0.1/stream.mjpg", False))
    stream.open()
    assert int(stream.read()[0, 0, 0]) == 23  # still no stale frame got through
    stream.close()


def test_files_and_cameras_keep_every_frame(monkeypatch):
    import cv2

    monkeypatch.setattr(cv2, "VideoCapture", _BufferedStream)
    for spec in (SourceSpec("/some/clip.mp4", False), SourceSpec("/dev/video0", True)):
        g = CvGrabber(spec, CaptureSettings(realtime_files=False))
        g.open()
        assert int(g.read()[0, 0, 0]) == 1  # nothing is dropped: there is no backlog to drop
        g.close()


def test_probe_source(tmp_path):
    clip = make_clip(tmp_path / "c.mp4", n=60)
    r = probe_source(SourceSpec(str(clip), False), CaptureSettings(loop_files=True), seconds=0.5)
    assert r.ok and r.size == (320, 240) and 15 < r.fps_measured < 45
    bad = probe_source(SourceSpec(str(tmp_path / "x.mp4"), False))
    assert not bad.ok and "cannot open" in bad.error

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


def test_probe_source(tmp_path):
    clip = make_clip(tmp_path / "c.mp4", n=60)
    r = probe_source(SourceSpec(str(clip), False), CaptureSettings(loop_files=True), seconds=0.5)
    assert r.ok and r.size == (320, 240) and 15 < r.fps_measured < 45
    bad = probe_source(SourceSpec(str(tmp_path / "x.mp4"), False))
    assert not bad.ok and "cannot open" in bad.error

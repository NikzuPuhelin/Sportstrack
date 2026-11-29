import threading
import time
from itertools import pairwise

import numpy as np
import pytest

from sportstrack.live import CameraStream, LiveCapture, LiveFrameSource

from .live_helpers import FakeGrabber

IMG = np.zeros((4, 4, 3), np.uint8)


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


def rig(*cams, clock=None):
    """cams: (id, fps-for-residual, [timestamps]); frames are pushed without threads."""
    clock = clock or Clock()
    streams = {}
    for cid, stamps in cams:
        s = CameraStream(cid, FakeGrabber, clock=clock)
        for ts in stamps:
            s.push(IMG, timestamp=ts)
        streams[cid] = s
    return LiveCapture(streams), clock


def test_reference_instant_is_newest_time_every_camera_has_reached():
    cap, clock = rig(("a", [99.90, 99.933, 99.966, 100.0]), ("b", [99.92, 99.953, 99.986]))
    clock.t = 100.001
    src = LiveFrameSource(cap, target_fps=30, epoch=99.0, clock=clock)
    s = src.poll()
    # camera b's newest frame (99.986) bounds the set; 'a' contributes its nearest frame
    assert s.timestamp == pytest.approx(0.986)
    assert s.frames["b"].source_index == 2 and s.frames["a"].source_index == 3
    assert s.frames["b"].sub_frame_residual == pytest.approx(0.0)
    # a's frame (100.0) is later than t_ref -> negative residual, in source frames of camera a
    assert s.frames["a"].sub_frame_residual == pytest.approx(
        (99.986 - 100.0) * cap.streams["a"].fps, rel=1e-6
    )
    assert -0.6 < s.frames["a"].sub_frame_residual < 0
    assert s.index == 0 and s.frames["a"].index == 0


def test_output_rate_is_capped_and_needs_new_frames():
    cap, clock = rig(("a", [100.0]), ("b", [100.0]))
    clock.t = 100.01
    src = LiveFrameSource(cap, target_fps=10, epoch=100.0, clock=clock)
    assert src.poll() is not None
    assert src.poll() is None  # nothing new
    for s in cap.streams.values():
        s.push(IMG, timestamp=100.02)  # only 20 ms later: faster than 10 fps allows
    clock.t = 100.03
    assert src.poll() is None
    for s in cap.streams.values():
        s.push(IMG, timestamp=100.10)
    clock.t = 100.11
    second = src.poll()
    assert second is not None and second.index == 1 and second.timestamp == pytest.approx(0.10)


def test_stale_camera_is_ignored_and_returns_when_alive():
    cap, clock = rig(("a", [100.0, 100.1, 100.2]), ("b", [98.0]))
    clock.t = 100.25
    src = LiveFrameSource(
        cap, target_fps=10, stale_after_s=1.0, min_cameras=1, epoch=100.0, clock=clock
    )
    s = src.poll()
    assert set(s.frames) == {"a"}  # b has been silent for 2.25 s
    cap.streams["b"].push(IMG, timestamp=100.38)
    cap.streams["a"].push(IMG, timestamp=100.39)
    clock.t = 100.40
    s = src.poll()
    assert set(s.frames) == {"a", "b"}


def test_min_cameras_gate():
    cap, clock = rig(("a", [100.0]), ("b", [90.0]))
    clock.t = 100.01
    assert LiveFrameSource(cap, min_cameras=2, epoch=100.0, clock=clock).poll() is None
    assert LiveFrameSource(cap, min_cameras=1, epoch=100.0, clock=clock).poll() is not None


def test_camera_too_far_from_reference_is_left_out():
    # b's frames bracket a's instant (100.0) at 0.2 s and 0.5 s: nothing within max_skew_s
    cap, clock = rig(("a", [100.0]), ("b", [99.80, 100.5]))
    clock.t = 100.51
    src = LiveFrameSource(cap, min_cameras=1, max_skew_s=0.04, epoch=100.0, clock=clock)
    s = src.poll()
    assert set(s.frames) == {"a"} and src.frames_dropped_by_skew == 1
    # ...and with a generous skew budget it is aligned (using the 99.80 frame, residual > 0)
    src2 = LiveFrameSource(cap, min_cameras=1, max_skew_s=0.3, epoch=100.0, clock=clock)
    s2 = src2.poll()
    assert set(s2.frames) == {"a", "b"} and s2.frames["b"].source_index == 0
    assert s2.frames["b"].sub_frame_residual > 0  # ideal instant is later than the sampled frame


def test_target_fps_validation():
    cap, _ = rig(("a", [1.0]))
    with pytest.raises(ValueError):
        LiveFrameSource(cap, target_fps=0)


def test_iteration_with_threads_respects_duration_and_rate():
    cap = LiveCapture(
        {
            "a": CameraStream("a", lambda: FakeGrabber(fps=60)),
            "b": CameraStream("b", lambda: FakeGrabber(fps=30)),
        }
    )
    cap.start()
    src = LiveFrameSource(cap, target_fps=15, max_duration_s=1.0)
    sets = list(src)
    src.close()
    assert 4 <= len(sets) <= 17  # ~15 expected; slow CI machines may deliver fewer
    ts = [s.timestamp for s in sets]
    assert ts == sorted(ts) and all(b - a > 0.04 for a, b in pairwise(ts))
    assert all(set(s.frames) == {"a", "b"} for s in sets)
    # sub-frame residuals stay within half a source period (+ jitter allowance)
    assert max(abs(f.sub_frame_residual) for s in sets for f in s.frames.values()) < 1.0


def test_stop_event_ends_iteration_promptly():
    cap = LiveCapture({"a": CameraStream("a", lambda: FakeGrabber(fps=30))})
    cap.start()
    stop = threading.Event()
    src = LiveFrameSource(cap, target_fps=30, min_cameras=1, stop=stop)
    seen = []

    def consume():
        for s in src:
            seen.append(s)

    t = threading.Thread(target=consume)
    t.start()
    time.sleep(0.3)
    stop.set()
    t.join(3)
    src.close()
    assert not t.is_alive() and seen


# ------------------------------------------------------------------------------- independent mode


def test_independent_mode_gives_every_camera_its_newest_frame_without_waiting_for_the_slowest():
    # a: 30 fps, b: a 2 fps IP camera, c: a 60 fps webcam - nobody waits for anybody
    cap, clock = rig(
        ("a", [99.90, 99.933, 99.966, 100.0]),
        ("b", [99.5]),
        ("c", [99.95, 99.9667, 99.9833, 100.0]),
    )
    clock.t = 100.01
    src = LiveFrameSource(cap, target_fps=30, min_cameras=1, epoch=99.0, clock=clock, aligned=False)
    s = src.poll()
    assert set(s.frames) == {"a", "b", "c"}
    assert s.frames["a"].source_index == 3 and s.frames["c"].source_index == 3  # the newest
    assert s.frames["b"].timestamp == pytest.approx(0.5)  # keeps its own capture time
    assert s.frames["a"].timestamp == pytest.approx(1.0)
    assert s.timestamp == pytest.approx(1.0) and s.frames["a"].sub_frame_residual == 0.0
    assert src.frames_dropped_by_skew == 0  # out-of-step cameras are not "dropped"


def test_independent_mode_only_offers_frames_a_camera_has_not_shown_yet():
    cap, clock = rig(("a", [100.0]), ("b", [100.0]))
    clock.t = 100.01
    src = LiveFrameSource(
        cap, target_fps=10, min_cameras=1, epoch=100.0, clock=clock, aligned=False
    )
    assert set(src.poll().frames) == {"a", "b"}
    assert src.poll() is None  # nothing new
    cap.streams["a"].push(IMG, timestamp=100.2)  # only a has something new
    clock.t = 100.21
    s = src.poll()
    assert set(s.frames) == {"a"} and s.index == 1


def test_independent_mode_ignores_silent_cameras_and_welcomes_them_back():
    cap, clock = rig(("a", [100.0]), ("b", [90.0]))
    clock.t = 100.01
    src = LiveFrameSource(
        cap, target_fps=10, min_cameras=1, epoch=100.0, clock=clock, aligned=False
    )
    assert set(src.poll().frames) == {"a"}  # b has been quiet for 10 s
    cap.streams["b"].push(IMG, timestamp=100.3)
    clock.t = 100.31
    assert set(src.poll().frames) == {"b"}


def test_independent_mode_caps_the_rate_of_sets():
    cap, clock = rig(("a", [100.0]))
    clock.t = 100.01
    src = LiveFrameSource(
        cap, target_fps=10, min_cameras=1, epoch=100.0, clock=clock, aligned=False
    )
    assert src.poll() is not None
    cap.streams["a"].push(IMG, timestamp=100.03)  # 30 ms later: faster than 10 sets per second
    clock.t = 100.04
    assert src.poll() is None
    cap.streams["a"].push(IMG, timestamp=100.12)
    clock.t = 100.13
    assert src.poll() is not None


# ------------------------------------------------------------------------------- dynamic set


def test_cameras_can_join_and_leave_a_running_capture():
    cap, clock = rig(("a", [100.0]))
    src = LiveFrameSource(
        cap, target_fps=10, min_cameras=1, epoch=100.0, clock=clock, aligned=False
    )
    clock.t = 100.01
    assert set(src.poll().frames) == {"a"}
    late = CameraStream("late", FakeGrabber, clock=clock)
    late.push(IMG, timestamp=100.2)
    cap.add(late)
    clock.t = 100.21
    assert set(src.poll().frames) == {"late"}
    assert set(cap.streams) == {"a", "late"}
    assert cap.remove("late") is late and cap.remove("late") is None
    assert set(cap.streams) == {"a"}


def test_a_camera_id_can_only_be_in_the_capture_once():
    cap, clock = rig(("a", [100.0]))
    with pytest.raises(ValueError, match="already part"):
        cap.add(CameraStream("a", FakeGrabber, clock=clock))


def test_streams_is_a_snapshot_so_loops_survive_changes():
    cap, _ = rig(("a", [100.0]), ("b", [100.0]))
    for cid in cap.streams:  # mutate while looping over the snapshot
        cap.remove(cid)
    assert cap.streams == {}


def test_an_added_camera_starts_capturing_when_the_capture_is_running():
    cap, _ = rig(("a", [100.0]))
    cap.start()
    try:
        extra = CameraStream("extra", lambda: FakeGrabber(fps=200.0))
        cap.add(extra)
        deadline = time.monotonic() + 3
        while extra.latest() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert extra.latest() is not None
    finally:
        cap.stop()


def test_a_capture_may_start_empty_when_asked_to():
    cap = LiveCapture(allow_empty=True)
    assert cap.streams == {} and cap.status() == {}
    cap.start()
    cap.stop()
    with pytest.raises(ValueError):
        LiveCapture({})

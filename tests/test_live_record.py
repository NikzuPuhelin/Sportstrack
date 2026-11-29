import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from sportstrack.live import (
    CfrVideoWriter,
    OverlayRecorder,
    RawRecorder,
    RecorderError,
    RecordingController,
    Snapshot,
)
from sportstrack.live.record import MemoryBudget


def _frame_count(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def _img(v=100, size=(64, 48)):
    return np.full((size[1], size[0], 3), v, np.uint8)


def test_cfr_writer_follows_timestamps_not_call_rate(tmp_path):
    w = CfrVideoWriter(tmp_path / "a.mp4", fps=10, size=(64, 48))
    assert w.write(_img(), 5.00) == 1  # first frame defines t=0
    assert w.write(_img(), 5.02) == 0  # too soon for a 10 fps video: dropped
    assert w.write(_img(), 5.50) == 5  # a stall: the picture is held for the missing frames
    assert w.write(_img(), 5.61) == 1
    w.release()
    assert w.frames_written == 7 and _frame_count(tmp_path / "a.mp4") == 7


def test_cfr_writer_rescales_frames_of_the_wrong_size(tmp_path):
    w = CfrVideoWriter(tmp_path / "a.mp4", fps=10, size=(64, 48))
    w.write(_img(size=(128, 96)), 0.0)
    w.release()
    cap = cv2.VideoCapture(str(tmp_path / "a.mp4"))
    assert (int(cap.get(3)), int(cap.get(4))) == (64, 48)


def test_cfr_writer_rejects_bad_fps_and_codec(tmp_path):
    with pytest.raises(ValueError):
        CfrVideoWriter(tmp_path / "a.mp4", fps=0, size=(64, 48))
    with pytest.raises(RecorderError, match="no usable"):
        CfrVideoWriter(tmp_path / "b.mp4", fps=10, size=(64, 48), fourcc="ZZZZ")


def test_overlay_recorder_segments_and_idle_writes(tmp_path):
    rec = OverlayRecorder(tmp_path, fps=10)
    rec.write(_img(), 0.0)  # not recording: ignored, no file
    assert not list(tmp_path.glob("overlay_*"))
    rec.start()
    for i in range(5):
        rec.write(_img(i * 10), i * 0.1)
    rec.stop()
    rec.start()  # a second take gets its own file
    for i in range(3):
        rec.write(_img(), 10 + i * 0.1)
    rec.close()
    names = sorted(p.name for p in tmp_path.glob("overlay_*"))
    assert names == ["overlay_001.mp4", "overlay_002.mp4"]
    assert _frame_count(tmp_path / names[0]) == 5 and _frame_count(tmp_path / names[1]) == 3
    assert [p.name for p in rec.paths] == names


def test_overlay_recorder_uses_avi_for_mjpg(tmp_path):
    rec = OverlayRecorder(tmp_path, fps=10, fourcc="MJPG")
    rec.start()
    rec.write(_img(), 0.0)
    rec.close()
    assert (tmp_path / "overlay_001.avi").exists()


def test_raw_recorder_writes_video_and_exact_timestamps(tmp_path):
    rec = RawRecorder("cam1", tmp_path, fps=30)
    rec.on_frame("cam1", Snapshot(0, 1.0, _img()))  # not recording: ignored
    rec.start(origin=100.0)
    stamps = [100.5 + i * 0.0333 for i in range(20)]
    for i, ts in enumerate(stamps):
        rec.on_frame("cam1", Snapshot(i, ts, _img(i)))
    rec.stop()
    assert rec.frames_written == 20 and rec.dropped == 0
    video, sidecar = tmp_path / "raw_cam1_001.avi", tmp_path / "raw_cam1_001.timestamps.txt"
    assert _frame_count(video) == 20
    lines = sidecar.read_text().splitlines()
    assert lines[0] == "# camera: cam1" and lines[1].startswith("# columns")
    rows = [ln.split() for ln in lines[2:]]
    assert [int(r[0]) for r in rows] == list(range(20))
    assert float(rows[0][1]) == pytest.approx(0.5) and float(rows[19][1]) == pytest.approx(
        0.5 + 19 * 0.0333, abs=1e-4
    )


def test_raw_recorder_never_blocks_the_capture_thread(tmp_path):
    rec = RawRecorder("cam1", tmp_path, fps=30, queue_frames=2)
    rec.start()
    big = _img(size=(1280, 720))
    t0 = time.perf_counter()
    for i in range(60):
        rec.on_frame("cam1", Snapshot(i, i * 0.03, big))
    assert time.perf_counter() - t0 < 1.0  # queueing is non-blocking even if the disk lags
    rec.stop()
    assert rec.frames_written + rec.dropped == 60


def test_raw_recorder_new_take_new_file(tmp_path):
    rec = RawRecorder("c", tmp_path, fps=30)
    for _take in range(2):
        rec.start()
        rec.on_frame("c", Snapshot(0, 0.0, _img()))
        rec.stop()
    assert sorted(p.name for p in tmp_path.glob("raw_c_*.avi")) == [
        "raw_c_001.avi",
        "raw_c_002.avi",
    ]


def test_controller_switches_everything_together(tmp_path):
    overlay = OverlayRecorder(tmp_path, 10)
    raw = {"a": RawRecorder("a", tmp_path, 30)}
    ctl = RecordingController(overlay, raw, origin=0.0, fps_of=lambda cid: 24.0)
    assert ctl.available and not ctl.recording
    assert ctl.set_recording(True) and overlay.recording and raw["a"].recording
    assert raw["a"].fps == 24.0  # the camera's measured rate is used for the video header
    assert ctl.toggle() is False and not overlay.recording and not raw["a"].recording
    overlay.start()
    overlay.write(_img(), 0.0)
    ctl.close()
    assert ctl.files() == [str(overlay.paths[0])]  # the raw take received no frames: no file
    assert not list(tmp_path.glob("raw_a_*"))
    assert not RecordingController().available


# ------------------------------------------------------------------------------- many, changing sources


def test_the_overlay_recording_continues_in_a_new_file_when_the_picture_changes_size(tmp_path):
    marks = []
    rec = OverlayRecorder(
        tmp_path, fps=10, on_segment=lambda path, t, fps: marks.append((path.name, t))
    )
    rec.start()
    for i in range(5):
        rec.write(_img(size=(64, 48)), i * 0.1)  # one camera
    for i in range(30):
        rec.write(_img(size=(128, 48)), 1.0 + i * 0.1)  # a second one connects and stays
    rec.close()
    names = sorted(p.name for p in tmp_path.glob("overlay_*"))
    assert names == ["overlay_001.mp4", "overlay_002.mp4"]
    cap = cv2.VideoCapture(str(tmp_path / "overlay_002.mp4"))
    assert (int(cap.get(3)), int(cap.get(4))) == (128, 48)
    cap.release()
    assert [m[0] for m in marks] == names
    assert marks[1][1] == pytest.approx(2.0)  # cut once the new size had held for a second


def test_a_file_that_is_left_for_a_new_size_is_held_until_the_next_one_begins(tmp_path):
    marks = []
    rec = OverlayRecorder(
        tmp_path, fps=10, on_segment=lambda path, t, fps: marks.append((path.name, t))
    )
    rec.start()
    # a slow tracker: one picture every 0.8 s; a second camera connects at 1.6 s
    for t, v in ((0.0, 50), (0.8, 60)):
        rec.write(_img(v, size=(64, 48)), t)
    for t, v in ((1.6, 70), (2.4, 80), (3.2, 90)):
        rec.write(_img(v, size=(128, 48)), t)
    rec.close()
    assert marks[1] == ("overlay_002.mp4", pytest.approx(3.2))
    # the first file runs right up to where the second begins: Replay finds a picture at every
    # moment, and the last one is held through the gap between the tracker's frames
    assert _frame_count(tmp_path / "overlay_001.mp4") == 32
    cap = cv2.VideoCapture(str(tmp_path / "overlay_001.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 31)
    ok, last = cap.read()
    cap.release()
    assert ok and abs(float(last.mean()) - 80) < 3


def test_a_recording_that_is_switched_off_is_not_padded(tmp_path):
    rec = OverlayRecorder(tmp_path, fps=10)
    rec.start()
    for t in (0.0, 0.5):
        rec.write(_img(size=(64, 48)), t)
    rec.stop()
    assert _frame_count(tmp_path / "overlay_001.mp4") == 6  # it ends where the pictures end


def test_a_flapping_camera_does_not_cut_the_recording_into_pieces(tmp_path):
    rec = OverlayRecorder(tmp_path, fps=10)
    rec.start()
    for i in range(20):
        # the picture is 64 wide, but for 0.3 s a second camera blinks in
        size = (128, 48) if 5 <= i < 8 else (64, 48)
        rec.write(_img(size=size), i * 0.1)
    rec.close()
    assert [p.name for p in tmp_path.glob("overlay_*")] == ["overlay_001.mp4"]
    assert _frame_count(tmp_path / "overlay_001.mp4") == 20


def test_the_memory_budget_is_shared_and_never_negative():
    b = MemoryBudget(100)
    assert b.acquire(60) and not b.acquire(60) and b.used == 60
    b.release(60)
    b.release(60)
    assert b.used == 0 and b.acquire(100)


def test_raw_recorders_drop_frames_instead_of_hoarding_memory(tmp_path):
    img = _img(size=(320, 240))
    budget = MemoryBudget(img.nbytes * 3)  # three frames, for every camera together
    recs = [RawRecorder(f"c{i}", tmp_path, fps=30, budget=budget) for i in range(4)]
    for r in recs:
        r.start()
    t0 = time.perf_counter()
    for k in range(40):
        for i, r in enumerate(recs):
            r.on_frame(f"c{i}", Snapshot(k, k * 0.03, img))
    assert time.perf_counter() - t0 < 2.0  # never waited
    for r in recs:
        r.stop()
    assert budget.used == 0  # everything that was queued has given its memory back
    assert sum(r.frames_written for r in recs) + sum(r.dropped for r in recs) == 160
    assert sum(r.frames_written for r in recs) > 0


def test_a_camera_that_connects_during_a_recording_is_recorded_from_then_on(tmp_path):
    first = RawRecorder("a", tmp_path, 30)
    ctl = RecordingController(None, {"a": first}, origin=0.0)
    ctl.set_recording(True)
    late = RawRecorder("late", tmp_path, 30)
    ctl.add_raw("late", late)
    assert late.recording and set(ctl.raw) == {"a", "late"}
    late.on_frame("late", Snapshot(0, 1.0, _img()))
    first.on_frame("a", Snapshot(0, 1.0, _img()))
    ctl.remove_raw("late")  # ... and one that is unplugged keeps what it recorded
    assert not late.recording and set(ctl.raw) == {"a"}
    ctl.close()
    assert sorted(Path(f).name for f in ctl.files()) == ["raw_a_001.avi", "raw_late_001.avi"]


def test_a_camera_added_while_not_recording_waits_for_the_record_button(tmp_path):
    ctl = RecordingController(None, {}, origin=0.0)
    rec = RawRecorder("a", tmp_path, 30)
    ctl.add_raw("a", rec)
    assert not rec.recording
    ctl.set_recording(True)
    assert rec.recording
    ctl.close()

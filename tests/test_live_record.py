import time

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

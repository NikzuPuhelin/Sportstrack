import cv2
import numpy as np
import pytest

from sportstrack.config import SyncConfig
from sportstrack.ingest import (
    SyncedVideoReader,
    SyncError,
    VideoSource,
    detect_flash_time,
    find_audio_onset,
    interpolate_pose2d,
    letterbox,
    offsets_from_event_times,
    slice_boxes,
    unletterbox_points,
)
from sportstrack.rig import CameraSpec


def _write_video(path, n_frames, level_fn, fps=30.0, size=(64, 48)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert w.isOpened()
    for i in range(n_frames):
        w.write(np.full((size[1], size[0], 3), level_fn(i), dtype=np.uint8))
    w.release()
    return path


def test_offsets_from_event_times():
    offs = offsets_from_event_times({"a": 2.00, "b": 2.30, "c": 1.95}, reference="a")
    assert offs == pytest.approx({"a": 0.0, "b": 0.30, "c": -0.05})
    with pytest.raises(SyncError):
        offsets_from_event_times({"a": 1.0}, reference="zzz")


def test_find_audio_onset_locates_a_clap():
    sr = 48_000
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.002, sr)  # 1 s of background noise
    x[int(0.35 * sr) : int(0.35 * sr) + 240] += rng.normal(0, 0.5, 240)  # 5 ms burst
    assert find_audio_onset(x, sr) == pytest.approx(0.35, abs=0.004)


def test_find_audio_onset_rejects_silence():
    with pytest.raises(SyncError):
        find_audio_onset(np.zeros(48_000), 48_000)


def test_detect_flash_time(tmp_path):
    path = _write_video(tmp_path / "flash.avi", 60, lambda i: 30 if i < 20 else 240)
    assert detect_flash_time(path) == pytest.approx(20 / 30, abs=1 / 30 + 1e-6)


def test_detect_flash_time_without_flash(tmp_path):
    path = _write_video(tmp_path / "flat.avi", 40, lambda i: 100 + (i % 2))
    with pytest.raises(SyncError):
        detect_flash_time(path)


def test_interpolate_pose2d():
    a = np.array([[0.0, 0.0, 0.9], [10.0, 10.0, 0.8], [5.0, 5.0, 0.7]])
    b = np.array([[2.0, 4.0, 0.6], [20.0, 20.0, 0.0], [5.0, 5.0, 0.9]])
    out = interpolate_pose2d(a, b, 0.25)
    assert np.allclose(out[0], [0.5, 1.0, 0.6])
    assert out[1, 2] == 0.0  # missing in one frame -> stays missing
    assert out[2, 2] == 0.7


def test_synced_reader_applies_offsets_and_trims_to_common_span(tmp_path):
    a = _write_video(tmp_path / "a.avi", 90, lambda i: 2 * i)
    b = _write_video(tmp_path / "b.avi", 90, lambda i: 2 * i)
    specs = [
        CameraSpec("A", str(a), "", 0.0),
        CameraSpec("B", str(b), "", 0.1),
    ]  # B runs 3 frames ahead
    reader = SyncedVideoReader(specs, SyncConfig())
    assert len(reader) in (86, 87)  # B has only 2.9 s of data after the offset

    frames = list(reader)
    assert len(frames) == len(reader)
    for i in (0, 10, 40):
        fa, fb = frames[i].frames["A"], frames[i].frames["B"]
        assert fa.source_index == i and fb.source_index == i + 3
        assert fa.image.mean() == pytest.approx(2 * i, abs=3)
        assert fb.image.mean() == pytest.approx(2 * (i + 3), abs=3)
        assert fb.sub_frame_residual == pytest.approx(0.0, abs=1e-6)
    assert reader.frame_sizes == {"A": (64, 48), "B": (64, 48)}
    reader.close()


def test_synced_reader_reports_sub_frame_residual(tmp_path):
    a = _write_video(tmp_path / "a.avi", 60, lambda i: i)
    b = _write_video(tmp_path / "b.avi", 60, lambda i: i)
    specs = [
        CameraSpec("A", str(a), "", 0.0),
        CameraSpec("B", str(b), "", 0.5 / 30),
    ]  # half a frame
    f = next(iter(SyncedVideoReader(specs)))
    assert abs(f.frames["B"].sub_frame_residual) == pytest.approx(0.5, abs=1e-6)


def test_video_source_random_access(tmp_path):
    p = _write_video(tmp_path / "v.avi", 50, lambda i: 4 * i)
    with VideoSource(p) as src:
        assert src.frame_count == 50 and src.fps == pytest.approx(30.0)
        for i in (0, 1, 2, 20, 21, 5, 49):  # sequential, skip-ahead and backward seeks
            assert src.read_at(i).mean() == pytest.approx(4 * i, abs=3)
        assert src.read_at(50) is None and src.read_at(-1) is None


def test_letterbox_roundtrip_and_shape():
    img = np.zeros((720, 1280, 3), np.uint8)
    canvas, scale, pad = letterbox(img, 640)
    assert canvas.shape == (640, 640, 3) and scale == 0.5
    src_pt = np.array([[1000.0, 300.0]])
    canvas_pt = src_pt * scale + np.array(pad)
    assert np.allclose(unletterbox_points(canvas_pt, scale, pad), src_pt)


def test_slice_boxes_cover_the_frame():
    h, w = 1080, 1920
    boxes = slice_boxes(h, w, 640, 0.2)
    mask = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in boxes:
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h and (x1 - x0) <= 640 and (y1 - y0) <= 640
        mask[y0:y1, x0:x1] = True
    assert mask.all()
    assert slice_boxes(300, 400, 640, 0.2) == [(0, 0, 400, 300)]  # frame smaller than a tile

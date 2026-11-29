import errno
import struct

import pytest

from sportstrack.live import assign_camera_ids, list_capture_devices, parse_querycap, parse_source
from sportstrack.live.devices import (
    V4L2_CAP_DEVICE_CAPS,
    V4L2_CAP_STREAMING,
    V4L2_CAP_VIDEO_CAPTURE,
    V4L2_CAP_VIDEO_CAPTURE_MPLANE,
    query_capabilities,
)

V4L2_CAP_META_CAPTURE = 0x00800000


def querycap(
    card=b"HD Webcam", driver=b"uvcvideo", bus=b"usb-0000:00:14.0-2", caps=0, device_caps=0
):
    return struct.pack("=16s32s32sIII12x", driver, card, bus, 0x60A00, caps, device_caps)


CAPTURE_NODE = querycap(caps=V4L2_CAP_DEVICE_CAPS | V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING | 0x00800000,
                        device_caps=V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING)  # fmt: skip
META_NODE = querycap(caps=V4L2_CAP_DEVICE_CAPS | V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_STREAMING | 0x00800000,
                     device_caps=V4L2_CAP_META_CAPTURE | V4L2_CAP_STREAMING)  # fmt: skip


def test_querycap_struct_is_decoded():
    dev = parse_querycap("/dev/video0", CAPTURE_NODE)
    assert (dev.name, dev.driver, dev.bus_info) == ("HD Webcam", "uvcvideo", "usb-0000:00:14.0-2")
    assert dev.can_capture and dev.streaming and dev.index == 0 and dev.camera_id == "video0"


def test_metadata_node_of_a_usb_camera_is_not_a_capture_device():
    """Each UVC webcam exposes a second node for metadata - it must not be listed twice."""
    meta = parse_querycap("/dev/video1", META_NODE)
    assert not meta.can_capture


def test_multiplanar_capture_devices_count():
    buf = querycap(caps=V4L2_CAP_DEVICE_CAPS, device_caps=V4L2_CAP_VIDEO_CAPTURE_MPLANE)
    assert parse_querycap("/dev/video3", buf).can_capture


def test_devices_without_device_caps_use_global_capabilities():
    assert parse_querycap("/dev/video0", querycap(caps=V4L2_CAP_VIDEO_CAPTURE)).can_capture


def test_listing_filters_orders_and_reports_permissions():
    table = {
        "/dev/video10": CAPTURE_NODE,
        "/dev/video2": CAPTURE_NODE,
        "/dev/video3": META_NODE,
        "/dev/video4": None,  # not a V4L2 node
        "/dev/video5": PermissionError(),
        "/dev/video6": OSError(errno.EBUSY, "busy"),
    }

    def fake_query(path):
        v = table[path]
        if isinstance(v, Exception):
            raise v
        return v

    found = list_capture_devices(table, query=fake_query)
    assert [d.path for d in found] == ["/dev/video2", "/dev/video10"]  # numeric, not lexicographic

    everything = list_capture_devices(table, query=fake_query, include_unusable=True)
    by_path = {d.path: d for d in everything}
    assert "video" in by_path["/dev/video5"].error and not by_path["/dev/video5"].can_capture
    assert by_path["/dev/video6"].error
    assert "/dev/video3" in by_path and not by_path["/dev/video3"].can_capture
    assert "/dev/video4" not in by_path


def test_real_ioctl_on_a_non_v4l2_file_means_not_a_camera():
    assert query_capabilities("/dev/null") is None


@pytest.mark.parametrize(
    "spec, target, v4l2",
    [
        ("0", "/dev/video0", True),
        (3, "/dev/video3", True),
        ("video2", "/dev/video2", True),
        ("/dev/video7", "/dev/video7", True),
        ("rtsp://cam.local/stream", "rtsp://cam.local/stream", False),
        ("clip.mp4", "clip.mp4", False),
    ],
)
def test_source_specs(spec, target, v4l2):
    s = parse_source(spec)
    assert (s.target, s.v4l2) == (target, v4l2)


def test_empty_spec_is_rejected():
    with pytest.raises(ValueError):
        parse_source("  ")


def test_camera_ids_never_contain_credentials():
    ids = assign_camera_ids(
        [
            "rtsp://admin:hunter2@192.168.1.9:554",  # no path: named by its host
            "rtsp://admin:hunter2@192.168.1.10/cam?user=admin&password=hunter2&channel=1",
            "rtsp://admin:hunter2@192.168.1.11:554/Streaming/Channels/101",
        ]
    )
    assert list(ids) == ["192_168_1_9", "cam", "101"]
    assert "hunter2" not in "".join(ids)


def test_a_source_spec_never_shows_its_secrets():
    spec = parse_source("rtsp://admin:hunter2@10.0.0.5/s?token=abc&channel=2")
    assert spec.target.endswith("channel=2") and "hunter2" in spec.target  # what is opened is exact
    for shown in (spec.label, repr(spec), str(spec)):
        assert "hunter2" not in shown and "abc" not in shown and "channel=2" in shown


def test_camera_ids_are_unique_and_readable():
    ids = assign_camera_ids(
        ["0", "/dev/video2", "rtsp://h/live", "a/game.mp4", "b/game.mp4", "x y.mp4"]
    )
    assert list(ids) == ["video0", "video2", "live", "game", "game_2", "x_y"]

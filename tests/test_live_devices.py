import errno
import struct
import sys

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


@pytest.fixture
def linux(monkeypatch):
    """Cameras as Linux names them (``/dev/videoN``), whatever this machine is."""
    from sportstrack.live import devices

    monkeypatch.setattr(devices, "V4L2", True)
    monkeypatch.setattr(devices, "WINDOWS", False)
    return devices


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="a real V4L2 ioctl")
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
def test_source_specs(linux, spec, target, v4l2):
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


def test_camera_ids_are_unique_and_readable(linux):
    ids = assign_camera_ids(
        ["0", "/dev/video2", "rtsp://h/live", "a/game.mp4", "b/game.mp4", "x y.mp4"]
    )
    assert list(ids) == ["video0", "video2", "live", "game", "game_2", "x_y"]


# ------------------------------------------------------------------------------- Windows: DirectShow, cameras by number


@pytest.fixture
def windows(monkeypatch):
    """Pretend to be Windows: cameras are ``videoN``, opened by their number."""
    from sportstrack.live import devices

    monkeypatch.setattr(devices, "V4L2", False)
    monkeypatch.setattr(devices, "WINDOWS", True)
    return devices


@pytest.mark.parametrize(
    "spec, target, device",
    [
        ("0", "video0", True),
        (3, "video3", True),
        ("video2", "video2", True),
        ("/dev/video7", "/dev/video7", False),  # a Linux node means nothing there: taken as a path
        ("rtsp://cam.local/stream", "rtsp://cam.local/stream", False),
        (r"C:\Videos\match.mp4", r"C:\Videos\match.mp4", False),
    ],
)
def test_on_windows_a_camera_is_its_number(windows, spec, target, device):
    s = windows.parse_source(spec)
    assert (s.target, s.device, s.v4l2) == (target, device, device)
    assert windows.default_camera_id(spec, 0) == (
        target if device else windows.default_camera_id(spec, 0)
    )
    if device:
        assert windows.capture_target(s) == int(
            target[5:]
        )  # what cv2.VideoCapture(index, CAP_DSHOW) wants
    else:
        assert windows.capture_target(s) == target


def test_on_windows_the_directshow_inputs_are_the_cameras(windows):
    inputs = [("Integrated Webcam", r"\\?\usb#vid_0c45&pid_6a10"), ("", "")]
    found = windows.list_capture_devices(windows_inputs=lambda: inputs)
    assert [(d.path, d.name, d.driver, d.bus_info, d.can_capture) for d in found] == [
        ("video0", "Integrated Webcam", "DirectShow", r"\\?\usb#vid_0c45&pid_6a10", True),
        ("video1", "Camera 1", "DirectShow", "", True),  # a device without a name still is one
    ]
    assert [(d.index, d.camera_id) for d in found] == [(0, "video0"), (1, "video1")]
    assert windows.list_capture_devices(windows_inputs=lambda: []) == []


def test_a_system_without_a_camera_list_lists_nothing(monkeypatch):
    from sportstrack.live import devices

    monkeypatch.setattr(devices, "V4L2", False)
    monkeypatch.setattr(devices, "WINDOWS", False)  # macOS: opened by number, nothing listed
    assert devices.list_capture_devices() == []
    assert devices.parse_source("1").target == "video1"


def test_the_sources_registry_speaks_the_systems_camera_addresses(windows):
    from sportstrack.live import sources

    assert sources.classify_target("2") == (sources.CAMERA, "video2")
    assert sources.classify_target("video5") == (sources.CAMERA, "video5")
    assert (
        sources.kind_of("video5") == sources.CAMERA
        and sources.kind_of(r"C:\clip.mp4") == sources.FILE
    )


def test_each_system_opens_its_cameras_with_its_own_backend(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    from sportstrack import system
    from sportstrack.live.capture import device_backend

    for windows, macos, expected in (
        (True, False, cv2.CAP_DSHOW),
        (False, True, cv2.CAP_AVFOUNDATION),
        (False, False, cv2.CAP_V4L2),
    ):
        monkeypatch.setattr(system, "IS_WINDOWS", windows)
        monkeypatch.setattr(system, "IS_MACOS", macos)
        assert device_backend() == expected


@pytest.mark.skipif(sys.platform != "win32", reason="DirectShow")
def test_directshow_can_be_asked_for_its_video_inputs():
    from sportstrack.live.devices import directshow_video_inputs, list_capture_devices

    inputs = directshow_video_inputs()  # (a CI machine has no camera: an empty list, not an error)
    assert isinstance(inputs, list) and all(
        isinstance(n, str) and isinstance(p, str) for n, p in inputs
    )
    assert [d.path for d in list_capture_devices()] == [f"video{i}" for i in range(len(inputs))]

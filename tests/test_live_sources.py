"""The registry of sources: only what is connected is listed, with no limit on how many there are."""

import socket
import threading
import time

import pytest

from sportstrack.live import sources as src
from sportstrack.live.devices import CaptureDevice
from sportstrack.live.sources import (
    CAMERA,
    FILE,
    STREAM,
    SavedSource,
    SourceError,
    SourceInfo,
    SourceRegistry,
    check_reachable,
    classify_target,
    mask_target,
    scan_cameras,
    slugify,
)


def cam(n, name="Webcam", usable=True, error=None):
    return SourceInfo(
        f"video{n}", f"{name} {n}", CAMERA, f"/dev/video{n}", usable=usable, error=error
    )


class World:
    """What is plugged in: the cameras and which network hosts answer."""

    def __init__(self):
        self.cameras: list[SourceInfo] = []
        self.up: set[str] = set()
        self.checks = 0

    def discover(self):
        return list(self.cameras)

    def check(self, target, kind):
        self.checks += 1
        return (target in self.up), (None if target in self.up else "no route to host")


@pytest.fixture
def world():
    return World()


def registry(world, saved=(), **kw):
    kw.setdefault("clock", time.monotonic)
    return SourceRegistry(saved, discover=world.discover, check=world.check, **kw)


# ------------------------------------------------------------------------------- targets


@pytest.mark.parametrize("raw", ["2", "video2", "/dev/video2", " 2 "])
def test_a_device_number_or_node_is_a_camera(raw):
    assert classify_target(raw) == (CAMERA, "/dev/video2")


def test_streams_are_accepted_with_their_scheme_lowercased():
    assert classify_target("RTSP://cam.local:8554/live") == (STREAM, "rtsp://cam.local:8554/live")
    assert classify_target("http://10.0.0.5/video.mjpg")[0] == STREAM


@pytest.mark.parametrize(
    "raw, why",
    [
        ("", "enter a stream address"),
        ("file:///etc/passwd", "not supported"),
        ("ftp://host/x", "not supported"),
        ("udp://239.0.0.1:5000", "not supported"),
        ("rtsp:///nohost", "no host"),
        ("rtsp://host:99999/x", "bad port"),
        ("lavfi:testsrc", "no such video file"),
        ("concat:a.mp4|b.mp4", "no such video file"),
        ("/definitely/not/here.mp4", "no such video file"),
    ],
)
def test_anything_else_is_refused_with_a_reason(raw, why):
    with pytest.raises(SourceError, match=why):
        classify_target(raw)


def test_a_file_is_accepted_only_if_it_exists(tmp_path):
    f = tmp_path / "match.mp4"
    f.write_bytes(b"x")
    assert classify_target(str(f)) == (FILE, str(f.resolve()))
    with pytest.raises(SourceError):
        classify_target(str(tmp_path))  # a folder is not a video


def test_credentials_are_never_shown():
    assert mask_target("rtsp://admin:hunter2@192.168.1.9:554/s1") == "rtsp://***@192.168.1.9:554/s1"
    assert mask_target("rtsp://cam/x") == "rtsp://cam/x"
    assert mask_target("/videos/a.mp4") == "/videos/a.mp4"
    info = SourceInfo("a", "A", STREAM, "rtsp://u:p@h/x", saved=True)
    assert "p@" not in str(info.to_dict()) and info.target == "rtsp://u:p@h/x"


@pytest.mark.parametrize(
    ("raw", "shown"),
    [
        ("rtsp://h/x?user=a&password=b&channel=1", "rtsp://h/x?user=a&password=***&channel=1"),
        ("http://h/s?Token=abc#f", "http://h/s?Token=***#f"),
        ("rtsp://u:p@h:8554/x?apikey=k1&subtype=0", "rtsp://***@h:8554/x?apikey=***&subtype=0"),
        ("rtsp://h/x?channel=1&subtype=0", "rtsp://h/x?channel=1&subtype=0"),  # nothing to hide
    ],
)
def test_secrets_in_the_query_string_are_hidden_too(raw, shown):
    assert mask_target(raw) == shown
    assert mask_target(mask_target(raw)) == shown  # masking twice changes nothing


def test_slugs_are_safe_for_filenames():
    assert slugify("Front door / North!") == "front_door_north"
    assert slugify("日本語") == "source"
    assert len(slugify("x" * 200)) <= 40


# ------------------------------------------------------------------------------- reachability


def test_files_and_streams_are_checked_cheaply(tmp_path):
    f = tmp_path / "a.mp4"
    f.write_bytes(b"x")
    assert check_reachable(str(f), FILE) == (True, None)
    assert check_reachable(str(tmp_path / "gone.mp4"), FILE) == (False, "file not found")

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    try:
        assert check_reachable(f"rtsp://127.0.0.1:{port}/live", STREAM) == (True, None)
    finally:
        server.close()
    ok, err = check_reachable(f"rtsp://127.0.0.1:{port}/live", STREAM, timeout=0.5)
    assert not ok and err  # nobody listens any more


def test_scan_cameras_lists_usable_ones_and_ones_that_cannot_be_opened(monkeypatch):
    devices = [
        CaptureDevice("/dev/video0", "HD Webcam", "uvcvideo", "usb-1", True),
        CaptureDevice("/dev/video1", "HD Webcam", "uvcvideo", "usb-1", False),  # metadata node
        CaptureDevice("/dev/video4", "", "", "", False, False, error="permission denied"),
    ]
    monkeypatch.setattr(src, "list_capture_devices", lambda include_unusable=False: devices)
    found = scan_cameras()
    assert [(c.id, c.usable) for c in found] == [("video0", True), ("video4", False)]
    assert found[0].detail == "uvcvideo · usb-1" and found[1].error == "permission denied"


# ------------------------------------------------------------------------------- registry


def test_cameras_appear_and_disappear_as_they_are_plugged_in(world):
    reg = registry(world)
    reg.refresh()
    assert reg.connected() == []
    v0 = reg.version
    world.cameras = [cam(0), cam(2)]
    reg.refresh()
    assert [s.id for s in reg.connected()] == ["video0", "video2"] and reg.version > v0
    v1 = reg.version
    reg.refresh()
    assert reg.version == v1  # nothing changed, nothing announced
    world.cameras = [cam(2)]
    reg.refresh()
    assert [s.id for s in reg.connected()] == ["video2"] and reg.version > v1


def test_a_camera_that_cannot_be_opened_is_listed_as_connected_but_unusable(world):
    world.cameras = [cam(0), cam(5, usable=False, error="permission denied")]
    reg = registry(world)
    reg.refresh()
    sick = reg.get("video5")
    assert sick is not None and not sick.usable and sick.error == "permission denied"


def test_a_saved_stream_is_listed_only_while_it_answers(world):
    reg = registry(world, connected_every_s=0.0, disconnected_every_s=0.0)
    world.up = {"rtsp://door.local/s1"}
    info = reg.add("rtsp://door.local/s1", "Front door")
    assert info.connected and info.saved and info.name == "Front door"
    assert [s.name for s in reg.connected()] == ["Front door"]

    world.up.clear()
    v = reg.version
    reg.refresh(wait=True)
    assert reg.connected() == [] and reg.version > v  # gone from the list ...
    assert [s.name for s in reg.saved()] == ["Front door"]  # ... but not forgotten
    assert reg.get("front_door") is None and reg.get_saved("front_door").error

    world.up = {"rtsp://door.local/s1"}
    reg.refresh(wait=True)
    assert [s.id for s in reg.connected()] == ["front_door"]  # and back by itself


def test_a_saved_source_that_is_offline_when_added_stays_hidden_until_it_comes_up(world):
    reg = registry(world, connected_every_s=0.0, disconnected_every_s=0.0)
    info = reg.add("rtsp://garage.local/x")
    assert not info.connected and info.error == "no route to host"
    assert reg.connected() == [] and len(reg.saved()) == 1
    world.up = {"rtsp://garage.local/x"}
    reg.refresh(wait=True)
    assert [s.name for s in reg.connected()] == ["garage.local · x"]


def test_add_refuses_duplicates_and_capture_devices(world, tmp_path):
    reg = registry(world)
    reg.add("rtsp://a/x", "Cam A")
    with pytest.raises(SourceError, match="already added as 'Cam A'"):
        reg.add("rtsp://a/x")
    with pytest.raises(SourceError, match="found by themselves"):
        reg.add("/dev/video0")
    with pytest.raises(SourceError, match="not supported"):
        reg.add("file:///etc/passwd")


def test_ids_are_unique_filesystem_safe_and_never_collide_with_cameras(world):
    reg = registry(world)
    a = reg.add("rtsp://a/x", "Front door")
    b = reg.add("rtsp://b/x", "Front door")
    c = reg.add("rtsp://c/x", "video0")
    assert (a.id, b.id) == ("front_door", "front_door_2")
    assert c.id != "video0" and c.id.startswith("video0")


def test_saved_sources_are_handed_to_the_persistence_callback(world):
    seen = []
    reg = registry(world, on_saved_change=lambda s: seen.append([x.id for x in s]))
    reg.add("rtsp://a/x", "A")
    reg.add("rtsp://b/x", "B")
    assert reg.remove("a") and not reg.remove("a")
    assert seen == [["a"], ["a", "b"], ["b"]]


def test_saved_sources_come_back_after_a_restart(world):
    world.up = {"rtsp://a/x"}
    reg = registry(world, [SavedSource("a", "A", "rtsp://a/x")], connected_every_s=0.0)
    assert reg.connected() == []  # not known to be there yet
    reg.refresh(wait=True)
    assert [s.id for s in reg.connected()] == ["a"]


def test_a_failing_check_or_scan_never_breaks_the_registry(world):
    def boom(target, kind):
        raise RuntimeError("dns exploded")

    reg = SourceRegistry(
        [SavedSource("a", "A", "rtsp://a/x")],
        discover=lambda: (_ for _ in ()).throw(OSError("no /dev")),
        check=boom,
        connected_every_s=0.0,
        disconnected_every_s=0.0,
    )
    reg.refresh(wait=True)
    assert reg.connected() == []
    assert reg.get_saved("a").error == "dns exploded"


def test_there_is_no_limit_on_the_number_of_sources(world):
    world.cameras = [cam(i) for i in range(64)]
    reg = registry(world, connected_every_s=0.0, disconnected_every_s=0.0)
    for i in range(500):
        world.up.add(f"rtsp://host{i}/s")
        reg.add(f"rtsp://host{i}/s", f"Camera {i}")
    reg.refresh(wait=True)
    listed = reg.connected()
    assert len(listed) == 64 + 500
    assert len({s.id for s in listed}) == len(listed)  # every id unique
    assert [s.id for s in listed[:3]] == ["video0", "video1", "video2"]  # cameras first


def test_checks_are_rate_limited_per_source(world):
    clock = [0.0]
    reg = SourceRegistry(
        [SavedSource("a", "A", "rtsp://a/x")],
        discover=world.discover,
        check=world.check,
        connected_every_s=4.0,
        disconnected_every_s=2.0,
        clock=lambda: clock[0],
    )
    reg.refresh(wait=True)
    n = world.checks
    reg.refresh(wait=True)
    assert world.checks == n  # not due yet
    clock[0] = 2.5  # offline sources are asked again sooner
    reg.refresh(wait=True)
    assert world.checks == n + 1


def test_wait_change_wakes_up_when_something_connects(world):
    reg = registry(world)
    since = reg.version
    threading.Timer(0.15, lambda: (setattr(world, "cameras", [cam(0)]), reg.refresh())).start()
    t0 = time.monotonic()
    assert reg.wait_change(since, timeout=3.0) > since
    assert time.monotonic() - t0 < 2.0


def test_the_monitor_keeps_the_list_current_on_its_own(world):
    reg = registry(world)
    reg.start(interval_s=0.05)
    try:
        world.cameras = [cam(0)]
        deadline = time.monotonic() + 3
        while not reg.connected() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert [s.id for s in reg.connected()] == ["video0"]
        world.cameras = []
        while reg.connected() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert reg.connected() == []
    finally:
        reg.close()

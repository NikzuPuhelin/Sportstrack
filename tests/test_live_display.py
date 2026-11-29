import json
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
import pytest

from sportstrack.live import DisplayUnavailable, MjpegServer, WindowSink, compose_mosaic, draw_hud
from sportstrack.live.display import grid_shape


def _img(v=90, size=(640, 360)):
    return np.full((size[1], size[0], 3), v, np.uint8)


@pytest.mark.parametrize(
    "n, shape",
    [(1, (1, 1)), (2, (1, 2)), (3, (2, 2)), (4, (2, 2)), (5, (2, 3)), (6, (2, 3)), (9, (3, 3))],
)
def test_grid_shapes(n, shape):
    assert grid_shape(n) == shape


def test_grid_needs_tiles():
    with pytest.raises(ValueError):
        grid_shape(0)


def test_mosaic_layout_aspect_and_no_signal_panel():
    m = compose_mosaic({"a": _img(200), "b": None, "c": _img(50, (320, 180))}, tile_width=320)
    assert m.shape == (360, 640, 3)  # 2x2 grid of 320x180 tiles, 16:9 kept
    assert m[10, 10].mean() == 200 and m[10, 330].mean() < 40  # a, and b's dark placeholder
    assert m[190, 10].mean() == 50  # c was resized to the tile size
    assert m[200:, 330:].sum() == 0  # unused 4th slot stays black
    assert (m[:180, 320:] > 0).any()  # "b: no signal" text was drawn


def test_mosaic_without_any_frame_still_renders():
    m = compose_mosaic({"a": None, "b": None}, tile_width=320)
    assert m.shape == (180, 640, 3)


def test_hud_draws_status_bar_and_record_dot():
    img = _img(200)
    out = draw_hud(img, ["12 fps", "players 2"], recording=True)
    assert out is img
    assert img[-5:].mean() < 100  # darkened status bar along the bottom
    assert (img[10:26, -80:-62, 2] > 200).any() and (img[10:26, -80:-62, 0] < 60).any()  # red dot
    clean = draw_hud(_img(200), [], recording=False)
    assert clean.mean() == 200


# ------------------------------------------------------------------------------- window


def test_window_needs_a_desktop(monkeypatch):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    with pytest.raises(DisplayUnavailable, match="--display http"):
        WindowSink("t", on_quit=lambda: None)


def test_window_explains_headless_opencv(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")

    def boom(*a, **k):
        raise cv2.error("no GUI")

    monkeypatch.setattr(cv2, "namedWindow", boom)
    with pytest.raises(DisplayUnavailable, match="opencv-python"):
        WindowSink("t", on_quit=lambda: None)


def test_window_keys(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *a, **k: None)
    events = []
    keys = iter([255, ord("r"), ord("q"), 27])
    monkeypatch.setattr(cv2, "waitKey", lambda ms: next(keys))
    w = WindowSink(
        "t", on_quit=lambda: events.append("quit"), on_toggle_record=lambda: events.append("rec")
    )
    for _ in range(4):
        w.show(_img())
    w.close()
    assert events == ["rec", "quit", "quit"]


# ------------------------------------------------------------------------------- HTTP stream


@pytest.fixture
def server():
    state = {"rec": False}

    def set_recording(on):
        state["rec"] = on
        return on

    srv = MjpegServer(
        port=0,
        quality=70,
        status=lambda: {"recording": state["rec"], "frames": 3},
        set_recording=set_recording,
    )
    srv.start()
    srv.state = state
    yield srv
    srv.stop()


def _get(url, **kw):
    return urllib.request.urlopen(url, timeout=3, **kw)


def test_server_snapshot_status_and_page(server):
    with pytest.raises(urllib.error.HTTPError) as e:  # nothing published yet
        _get(server.url + "snapshot.jpg")
    assert e.value.code == 503
    server.publish(_img(123))
    jpeg = _get(server.url + "snapshot.jpg").read()
    decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (360, 640, 3) and abs(int(decoded.mean()) - 123) <= 2
    assert json.loads(_get(server.url + "status.json").read()) == {"recording": False, "frames": 3}
    page = _get(server.url).read().decode()
    assert "/stream.mjpg" in page and "sportstrack" in page
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(server.url + "nope")
    assert e.value.code == 404


def test_server_streams_multipart_jpegs(server):
    server.publish(_img(10))
    resp = _get(server.url + "stream.mjpg")
    assert resp.headers["Content-Type"].startswith("multipart/x-mixed-replace")
    chunk = resp.read(4096)
    assert chunk.startswith(b"--frame\r\nContent-Type: image/jpeg") and b"\xff\xd8" in chunk
    server.publish(_img(20))  # a second frame follows
    more = resp.read(4096)
    assert b"\xff\xd8" in more
    resp.close()


def test_server_recording_control_and_origin_check(server):
    req = urllib.request.Request(server.url + "record?on=1", method="POST")
    assert json.loads(_get(req).read()) == {"recording": True} and server.state["rec"]
    req = urllib.request.Request(server.url + "record?on=0", method="POST")
    assert json.loads(_get(req).read()) == {"recording": False}
    # a web page on another origin must not be able to start recordings
    evil = urllib.request.Request(
        server.url + "record?on=1", method="POST", headers={"Origin": "http://evil.example"}
    )
    with pytest.raises(urllib.error.HTTPError) as e:
        _get(evil)
    assert e.value.code == 403 and not server.state["rec"]
    same = urllib.request.Request(
        server.url + "record?on=1",
        method="POST",
        headers={"Origin": f"http://localhost:{server.port}"},
    )
    # the Host header the client sends is "localhost:<port>", so same-origin is accepted
    assert json.loads(_get(same).read()) == {"recording": True}


def test_server_without_recording_hook_rejects_post():
    srv = MjpegServer(port=0)
    srv.start()
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(urllib.request.Request(srv.url + "record", method="POST"))
        assert e.value.code == 404
    finally:
        srv.stop()


def test_server_stop_releases_the_port():
    srv = MjpegServer(port=0)
    srv.start()
    port = srv.port
    srv.stop()
    again = MjpegServer(port=port)
    again.start()  # would raise "address already in use" if stop() leaked the socket
    again.stop()


def test_jpeg_is_encoded_once_per_frame(server):
    server.publish(_img(5))
    seq, img = server.wait_frame(-1)
    a = server.jpeg(seq, img)
    assert server.jpeg(seq, img) is a


def test_hub_publishes_the_chosen_camera_at_full_size_to_the_focus_sinks():
    from sportstrack.live.output import OutputHub

    got, mosaic = [], []
    hub = OutputHub(["a", "b"], sinks=[mosaic.append], focus_sinks=[got.append])
    tiles = {"a": _img(), "b": _img()}
    hub.submit(tiles, 0.0)  # nothing asked for: nothing sent
    assert got == [] and len(mosaic) == 1
    assert hub.set_focus("b") == "b" and hub.focus == "b"
    big = _img(size=(1280, 720))
    hub.submit(tiles, 0.1, focus_tile=big)
    assert got == [big] and len(mosaic) == 2
    with pytest.raises(ValueError, match="no camera"):
        hub.set_focus("c")
    assert hub.set_focus(None) is None and hub.focus is None


def test_a_broken_focus_viewer_never_stops_the_tracking():
    from sportstrack.live.output import OutputHub

    def boom(_img):
        raise RuntimeError("viewer gone")

    hub = OutputHub(["a"], focus_sinks=[boom])
    hub.submit({"a": _img()}, 0.0, focus_tile=_img())  # must not raise


def test_the_live_overlay_renders_the_focused_camera_large():
    import numpy as np

    from sportstrack.calibration import CameraModel, Intrinsics, look_at
    from sportstrack.live.output import FOCUS_WIDTH, LiveOverlay, OutputHub
    from sportstrack.types import CameraFrame, FrameResult

    K = np.array([[1100.0, 0, 960], [0, 1100.0, 540], [0, 0, 1.0]])
    R, t = look_at(np.array([0.0, -20.0, 6.0]), np.array([0.0, 0.0, 1.0]))
    cam = CameraModel.from_intrinsics("a", Intrinsics((1920, 1080), K, np.zeros(5)), R, t)
    big: list = []
    hub = OutputHub(["a"], tile_width=480, focus_sinks=[big.append])
    overlay = LiveOverlay({"a": cam}, hub)
    frame = CameraFrame("a", 0, 0.0, np.zeros((1080, 1920, 3), np.uint8))
    overlay.write({"a": frame}, FrameResult(0, 0.0, [], [], []), {})
    assert big == []  # not asked for
    hub.set_focus("a")
    overlay.write({"a": frame}, FrameResult(1, 0.1, [], [], []), {})
    assert len(big) == 1 and big[0].shape[1] == FOCUS_WIDTH and big[0].shape[1] > 480
    overlay.close()


# ------------------------------------------------------------------------------- only what is connected


def test_the_picture_never_grows_beyond_its_width_limit_however_many_cameras_there_are():
    from sportstrack.live.display import MIN_TILE_WIDTH, tile_width_for

    assert tile_width_for(4, 640, 1920) == 640  # 2 columns: 1280 px, no need to shrink
    assert tile_width_for(9, 640, 1920) == 640  # 3 columns: exactly 1920
    assert tile_width_for(16, 640, 1920) == 480  # 4 columns
    assert tile_width_for(100, 640, 1920) == 192  # 10 columns
    assert tile_width_for(100000, 640, 1920) == MIN_TILE_WIDTH  # still readable-ish, never zero
    assert tile_width_for(100, 640, None) == 640  # unlimited when asked
    tiles = {f"c{i}": _img(i, (320, 180)) for i in range(100)}
    m = compose_mosaic(tiles, tile_width=640, max_width=1920)
    assert m.shape[1] <= 1920 and m.shape[0] <= 1920


def test_the_waiting_panel_has_a_text_and_the_right_shape():
    from sportstrack.live.display import waiting_panel

    p = waiting_panel(640)
    assert p.shape == (360, 640, 3) and (p > 100).any()


def test_the_hub_shows_only_the_cameras_that_are_connected():
    from sportstrack.live.output import OutputHub

    live = {"a", "c"}
    mosaic = []
    hub = OutputHub(["a", "b", "c"], tile_width=320, sinks=[mosaic.append], visibility=lambda: live)
    hub.submit({"a": _img(), "b": _img(), "c": _img()}, 0.0)
    assert mosaic[-1].shape[1] == 640  # two tiles side by side, not three slots with a hole
    assert hub.shown == ["a", "c"] and "cams 2" in hub.summary_text
    live.add("b")
    hub.submit({}, 0.1)  # nothing new at all: the cached tiles are shown, b included
    assert (
        hub.shown == ["a", "b", "c"] and mosaic[-1].shape[1] == 640 and mosaic[-1].shape[0] == 360
    )


def test_a_camera_without_a_picture_yet_is_not_shown_even_if_it_is_connected():
    from sportstrack.live.output import OutputHub

    hub = OutputHub(["a", "b"], visibility=lambda: ["a", "b"])
    hub.submit({"a": _img(), "b": None}, 0.0)
    assert hub.shown == ["a"]


def test_without_a_visibility_rule_a_silent_camera_disappears_after_a_while():
    from sportstrack.live.output import OutputHub

    hub = OutputHub(["a", "b"], tile_width=64, tile_ttl_s=0.1)
    hub.submit({"a": _img(), "b": _img()}, 0.0)
    assert hub.shown == ["a", "b"]
    time.sleep(0.15)
    hub.submit({"a": _img()}, 0.2)  # b has been silent for longer than the ttl
    assert hub.shown == ["a"]
    hub.submit({"a": _img(), "b": _img()}, 0.3)  # ... and it is back as soon as it speaks
    assert hub.shown == ["a", "b"]


def test_with_no_camera_connected_the_picture_says_so():
    from sportstrack.live.output import OutputHub

    got = []
    hub = OutputHub(["a"], tile_width=320, sinks=[got.append], visibility=lambda: [])
    hub.submit({"a": _img()}, 0.0)
    assert hub.shown == [] and got[-1].shape[1] == 640 and "cams 0" in hub.summary_text
    assert (got[-1][: got[-1].shape[0] - 30] > 100).any()  # the waiting text, not a black frame


def test_cameras_can_be_added_to_and_removed_from_the_hub_while_it_runs():
    from sportstrack.live.output import OutputHub

    hub = OutputHub([], tile_width=64, visibility=lambda: hub.camera_ids)
    hub.add_camera("a")
    hub.add_camera("a")
    hub.submit({"a": _img(), "new": _img()}, 0.0)  # a tile from an unknown camera registers it
    assert hub.camera_ids == ["a", "new"]
    hub.set_focus("new")
    hub.remove_camera("new")
    assert hub.camera_ids == ["a"] and hub.focus is None  # the viewer is not left on a dead camera
    hub.submit({}, 0.1)
    assert hub.shown == ["a"]
    with pytest.raises(ValueError, match="no camera"):
        hub.set_focus("new")

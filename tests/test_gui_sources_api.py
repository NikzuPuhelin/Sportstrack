"""The GUI's view of sources: only what is connected, saved streams and files, and changing the
sources of a running session over HTTP."""

import json
import os
import stat

import pytest

from sportstrack.gui import GuiServer, PrefsStore
from sportstrack.live import ProbeResult, SourceInfo, SourceRegistry

from .live_helpers import make_clip
from .test_gui_manager import FakeSession
from .test_gui_server import Client, wait_for


class World:
    def __init__(self):
        self.cameras: list[SourceInfo] = []
        self.up: set[str] = set()

    def discover(self):
        return list(self.cameras)

    def check(self, target, kind):
        ok = target in self.up or (kind == "file" and os.path.isfile(target))
        return ok, (None if ok else "no route to host")


def cam(n, name="Webcam", usable=True, error=None):
    return SourceInfo(
        f"video{n}", f"{name} {n}", "camera", f"/dev/video{n}", usable=usable, error=error
    )


@pytest.fixture
def world():
    return World()


@pytest.fixture
def env(tmp_path, world):
    prefs = PrefsStore(tmp_path / "gui.json", tmp_path / "sessions")
    registry = SourceRegistry(
        prefs.saved_sources(),
        discover=world.discover,
        check=world.check,
        on_saved_change=prefs.set_saved_sources,
        connected_every_s=0.0,
        disconnected_every_s=0.0,
    )
    server = GuiServer(port=0, prefs=prefs, session_cls=FakeSession, sources=registry)
    server.start()
    FakeSession.instances, FakeSession.available, FakeSession.results = [], [], []
    yield type(
        "Env",
        (),
        {
            "server": server,
            "client": Client(server),
            "registry": registry,
            "prefs": prefs,
            "world": world,
        },
    )
    server.stop()
    registry.close()


def sources(env, **kw):
    status, body = env.client.get("/api/sources")
    assert status == 200
    return body


# ------------------------------------------------------------------------------- listing


def test_only_connected_sources_are_listed(env, world):
    world.cameras = [cam(0, "Logitech"), cam(2, "Capture card")]
    world.up = {"rtsp://door.local/s1"}
    env.registry.add("rtsp://door.local/s1", "Front door")
    env.registry.add("rtsp://garage.local/s1", "Garage")  # nothing answers there
    env.registry.refresh(wait=True)
    body = sources(env)
    names = [s["name"] for s in body["sources"]]
    assert names == ["Logitech 0", "Capture card 2", "Front door"]  # Garage is not there at all
    assert {s["kind"] for s in body["sources"]} == {"camera", "stream"}
    assert all(s["connected"] and not s["in_session"] for s in body["sources"])
    assert body["session_active"] is False
    world.cameras = [cam(2, "Capture card")]  # a webcam is unplugged
    env.registry.refresh(wait=True)
    after = sources(env)
    assert [s["name"] for s in after["sources"]] == ["Capture card 2", "Front door"]
    assert after["version"] > body["version"]  # a viewer can tell something changed


def test_there_is_no_limit_on_the_number_of_sources(env, world):
    world.cameras = [cam(i) for i in range(30)]
    for i in range(300):
        world.up.add(f"rtsp://h{i}/s")
        env.registry.add(f"rtsp://h{i}/s", f"Camera {i}")
    env.registry.refresh(wait=True)
    assert len(sources(env)["sources"]) == 330


def test_a_camera_that_cannot_be_opened_is_listed_with_the_reason(env, world):
    world.cameras = [
        cam(0),
        cam(3, usable=False, error="permission denied (add your user to the 'video' group)"),
    ]
    env.registry.refresh()
    sick = next(s for s in sources(env)["sources"] if s["id"] == "video3")
    assert sick["usable"] is False and "video' group" in sick["error"]


def test_credentials_never_reach_the_browser(env, world):
    world.up = {"rtsp://admin:hunter2@10.0.0.5/live"}
    status, body = env.client.json(
        "POST", "/api/sources", {"target": "rtsp://admin:hunter2@10.0.0.5/live", "name": "Yard"}
    )
    assert status == 201 and "hunter2" not in json.dumps(body)
    env.registry.refresh(wait=True)
    for path in ("/api/sources", "/api/sources/saved", "/api/prefs"):
        status, payload = env.client.get(path)
        assert status == 200 and "hunter2" not in json.dumps(payload), path
    assert "***@10.0.0.5" in json.dumps(sources(env))


# ------------------------------------------------------------------------------- saving


def test_adding_a_stream_says_whether_it_is_connected(env, world):
    world.up = {"rtsp://door.local/s1"}
    status, body = env.client.json(
        "POST", "/api/sources", {"target": "rtsp://door.local/s1", "name": "Front door"}
    )
    assert status == 201 and body["connected"] is True and body["source"]["name"] == "Front door"
    status, body = env.client.json("POST", "/api/sources", {"target": "rtsp://garage.local/x"})
    assert (
        status == 201
        and body["connected"] is False
        and "show up here as soon as it does" in body["message"]
    )
    assert [s["name"] for s in sources(env)["sources"]] == [
        "Front door"
    ]  # only the one that is there


def test_a_video_file_can_be_a_source(env, tmp_path):
    clip = make_clip(tmp_path / "match.mp4", n=10)
    status, body = env.client.json("POST", "/api/sources", {"target": str(clip)})
    assert status == 201 and body["connected"] and body["source"]["kind"] == "file"
    assert body["source"]["name"] == "match"


@pytest.mark.parametrize(
    "body, why",
    [
        ({"target": ""}, "enter a stream address"),
        ({"target": "file:///etc/passwd"}, "not supported"),
        ({"target": "lavfi:testsrc"}, "no such video file"),
        ({"target": "/dev/video0"}, "found by themselves"),
        ({"target": "rtsp://a/x", "name": 5}, "name must be text"),
    ],
)
def test_bad_sources_are_refused_with_a_reason(env, body, why):
    status, payload = env.client.json("POST", "/api/sources", body)
    assert status == 400 and why in payload["error"]


def test_a_source_cannot_be_added_twice(env):
    env.client.json("POST", "/api/sources", {"target": "rtsp://a/x", "name": "A"})
    status, payload = env.client.json("POST", "/api/sources", {"target": "rtsp://a/x"})
    assert status == 400 and "already added as 'A'" in payload["error"]


def test_saved_sources_are_managed_including_the_ones_that_are_offline(env, world):
    world.up = {"rtsp://a/x"}
    env.client.json("POST", "/api/sources", {"target": "rtsp://a/x", "name": "A"})
    env.client.json("POST", "/api/sources", {"target": "rtsp://b/x", "name": "B"})
    env.registry.refresh(wait=True)
    _status, body = env.client.get("/api/sources/saved")
    assert [(s["name"], s["connected"]) for s in body["sources"]] == [("A", True), ("B", False)]
    assert body["sources"][1]["error"] == "no route to host"
    assert env.client.json("POST", "/api/sources/remove", {"id": "b"})[0] == 200
    assert env.client.json("POST", "/api/sources/remove", {"id": "b"})[0] == 404
    assert [s["name"] for s in env.client.get("/api/sources/saved")[1]["sources"]] == ["A"]


def test_saved_sources_survive_a_restart_and_the_file_is_private(env, tmp_path, world):
    env.client.json("POST", "/api/sources", {"target": "rtsp://u:p@a/x", "name": "A"})
    path = tmp_path / "gui.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600  # it may hold a camera password
    assert "rtsp://u:p@a/x" in path.read_text()
    again = PrefsStore(path, tmp_path / "sessions")
    assert [(s.id, s.name) for s in again.saved_sources()] == [("a", "A")]
    assert "sources" not in again.snapshot()


def test_unreadable_saved_sources_in_the_settings_file_are_ignored(tmp_path):
    path = tmp_path / "gui.json"
    path.write_text(
        json.dumps(
            {
                "sources": [
                    {"id": "a", "name": "A", "target": "rtsp://a/x"},
                    {"id": 5},
                    "x",
                    {"id": "b"},
                ]
            }
        )
    )
    assert [s.id for s in PrefsStore(path, tmp_path / "s").saved_sources()] == ["a"]


# ------------------------------------------------------------------------------- looking at a source


def test_a_source_that_is_not_connected_cannot_be_probed_or_previewed(env):
    assert env.client.json("POST", "/api/sources/probe", {"id": "nope"})[0] == 404
    assert env.client.call("GET", "/api/sources/snapshot.jpg?id=nope")[0] == 404


def test_probing_a_source_reports_what_it_delivers(env, world, monkeypatch, tmp_path):
    clip = make_clip(tmp_path / "a.mp4", n=10, size=(320, 240))
    env.registry.add(str(clip), "Clip")
    seen = []
    monkeypatch.setattr(
        "sportstrack.gui.app.probe_source",
        lambda spec, settings, seconds=1.0: (
            seen.append(spec.target) or ProbeResult(True, (320, 240), 30.0, 29.5)
        ),
    )
    status, body = env.client.json("POST", "/api/sources/probe", {"id": "clip"})
    assert status == 200 and body == {
        "ok": True,
        "width": 320,
        "height": 240,
        "fps": 29.5,
        "error": None,
        "in_use": False,
    }
    assert seen == [str(clip.resolve())]


def test_a_camera_that_cannot_be_opened_is_not_probed(env, world):
    world.cameras = [cam(3, usable=False, error="permission denied")]
    env.registry.refresh()
    status, body = env.client.json("POST", "/api/sources/probe", {"id": "video3"})
    assert status == 409 and body["error"] == "permission denied"


def test_a_preview_of_a_video_file_is_a_jpeg(env, tmp_path):
    clip = make_clip(tmp_path / "a.mp4", n=12, size=(1280, 720))
    env.registry.add(str(clip), "Clip")
    status, headers, data = env.client.call("GET", "/api/sources/snapshot.jpg?id=clip")
    assert status == 200 and headers["content-type"] == "image/jpeg" and data[:2] == b"\xff\xd8"
    import cv2
    import numpy as np

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == 960  # large pictures are scaled down for the page


# ------------------------------------------------------------------------------- sessions


def _start(env, **body):
    status, payload = env.client.json(
        "POST", "/api/session/start", {"record_overlay": False, **body}
    )
    assert status == 202, payload
    wait_for(lambda: FakeSession.instances and FakeSession.instances[0].out_dir is not None, 10)
    return FakeSession.instances[0]


def test_a_session_started_over_http_gets_the_chosen_sources(env, world):
    world.cameras = [cam(0), cam(1)]
    env.registry.refresh()
    session = _start(env, source="sources", sources=["video1"], follow=False)
    assert session.opts.sources == {"video1": "/dev/video1"} and session.opts.follow is False
    st = env.client.get("/api/session")[1]
    assert st["state"] in ("starting", "live") and st["follow"] is False
    assert [s["in_session"] for s in sources(env)["sources"]] == [
        False,
        False,
    ]  # camA is the fake's own id


def test_sources_can_be_changed_while_the_session_runs(env, world):
    world.cameras = [cam(0), cam(1)]
    env.registry.refresh()
    _start(env, source="sources", sources=["video0"])
    FakeSession.available = [
        type("A", (), {"id": "video1", "name": "Webcam 1", "kind": "camera", "detail": ""})()
    ]
    st = env.client.get("/api/session")[1]
    assert [a["id"] for a in st["available"]] == ["video1"]  # offered, not forced on the session
    status, body = env.client.json(
        "POST", "/api/session/sources", {"add": ["video1"], "remove": ["camA"]}
    )
    assert status == 200 and sorted(body["cameras"]) == ["video1"]
    assert env.client.json("POST", "/api/session/sources", {"add": ["gone"]})[0] == 400
    assert env.client.json("POST", "/api/session/sources", {"add": "video1"})[0] == 400
    assert env.client.json("POST", "/api/session/sources", {"remove": [3]})[0] == 400


def test_changing_sources_without_a_session_is_a_conflict(env):
    status, body = env.client.json("POST", "/api/session/sources", {"add": ["video0"]})
    assert status == 409 and "no session is running" in body["error"]


def test_start_requests_for_sources_are_validated(env):
    for body, why in (
        ({"source": "sources", "sources": []}, "choose at least one source"),
        ({"source": "sources", "sources": [1]}, "list of source ids"),
        ({"source": "auto", "follow": "yes"}, "follow must be true or false"),
        ({"source": "sources", "sources": ["x"]}, "none of the chosen sources is connected"),
    ):
        status, payload = env.client.json("POST", "/api/session/start", body)
        assert status == 400 and why in payload["error"], (body, payload)


def test_a_preview_of_a_source_in_use_comes_from_the_running_session(env, world):
    world.cameras = [cam(0)]
    env.registry.refresh()
    _start(env, source="sources", sources=["video0"])
    # the fake session's own camera is "camA"; make the registry's id match what the session shows
    FakeSession.instances[0].capture._status["video0"] = FakeSession.instances[0].capture._status[
        "camA"
    ]
    st = env.client.json("POST", "/api/sources/probe", {"id": "video0"})[1]
    assert st["in_use"] is True and st["ok"] is True and st["width"] == 640
    status, _headers, data = env.client.call("GET", "/api/sources/snapshot.jpg?id=video0")
    assert status == 200 and data[:2] == b"\xff\xd8"

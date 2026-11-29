import threading
import time
from typing import ClassVar

import numpy as np
import pytest

from sportstrack.bench import RunSummary
from sportstrack.gui.manager import SessionConflictError, SessionManager
from sportstrack.gui.prefs import PrefsStore
from sportstrack.live import FramePublisher, LiveStartError
from sportstrack.skeleton import KP, NUM_KEYPOINTS
from sportstrack.types import (
    CameraObservations2D,
    EquipmentDetection2D,
    EventType,
    FrameResult,
    FrameResult2D,
    InteractionEvent,
)

from .conftest import make_equipment, make_player


class Obj:
    """Stand-in for a LiveCapture / OutputHub / RecordingController."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def status(self):
        return self._status

    def files(self):
        return self._files


class FakeSession:
    """Same surface as LiveSession, scripted by class attributes."""

    mode = "3d"
    results: ClassVar[list] = []
    behaviour: ClassVar = None  # callable(session) -> None; may raise
    instances: ClassVar[list] = []

    def __init__(self, cfg, opts):
        self.cfg, self.opts = cfg, opts
        self.stop_event = threading.Event()
        self.out_dir = None
        self.summary = None
        self.recording = False
        self.devices = {"camA": "/dev/video0"}
        self.follow = bool(opts.follow)
        self.capture = Obj(
            _status={
                "camA": {
                    "status": "online",
                    "fps": 29.9,
                    "frames": 12,
                    "size": [640, 360],
                    "reconnects": 0,
                    "error": None,
                }
            }
        )
        self.hub = Obj(
            _status={
                "fps": 24.5,
                "recording": False,
                "record_available": True,
                "frames": 0,
                "summary": "",
            },
            camera_ids=["camA", "camB"],
            focus=None,
        )

        def set_focus(camera):
            if camera is not None and camera not in self.hub.camera_ids:
                raise ValueError(f"no camera {camera!r}")
            self.hub.focus = camera
            return camera

        self.hub.set_focus = set_focus
        self.controller = Obj(_files=[])
        FakeSession.instances.append(self)

    # ---- the sources of a running session (same surface as LiveSession)
    available: ClassVar[list] = []

    def camera_status(self):
        return {
            c: {**cam, "device": self.devices.get(c, "")} for c, cam in self.capture._status.items()
        }

    def available_sources(self):
        return list(type(self).available)

    def source_ids(self):
        return list(self.capture._status)

    def latest_frame(self, camera_id):
        return np.zeros((6, 8, 3), np.uint8) if camera_id in self.capture._status else None

    def add_source(self, camera_id, target, label=None):
        if camera_id in self.capture._status:
            raise ValueError(f"{camera_id!r} is already part of the session")
        self.devices[camera_id] = label or target
        self.capture._status[camera_id] = {
            "status": "online", "fps": 25.0, "frames": 1, "size": [320, 240],
            "reconnects": 0, "error": None,
        }  # fmt: skip
        self.hub.camera_ids.append(camera_id)

    def remove_source(self, camera_id):
        if camera_id not in self.capture._status:
            return False
        del self.capture._status[camera_id]
        return True

    def stop(self):
        self.stop_event.set()

    def set_focus(self, camera):
        return self.hub.set_focus(camera)

    def set_recording(self, on=None):
        self.recording = (not self.recording) if on is None else on
        self.hub._status["recording"] = self.recording
        return self.recording

    def run(self):
        import pathlib
        import tempfile

        self.out_dir = pathlib.Path(tempfile.mkdtemp()) / "20261127_120000"
        self.out_dir.mkdir()
        self.mode = type(self).mode
        if type(self).behaviour:
            type(self).behaviour(self)
        for sink in self.opts.frame_sinks:
            sink(np.zeros((8, 8, 3), np.uint8))
        for r in type(self).results:
            self.opts.on_result(r)
        self.stop_event.wait(10)
        self.summary = {"frames": len(type(self).results)}
        return RunSummary(frames=len(type(self).results))


@pytest.fixture(autouse=True)
def reset_fake():
    FakeSession.mode, FakeSession.results, FakeSession.behaviour, FakeSession.instances = (
        "3d",
        [],
        None,
        [],
    )
    FakeSession.available = []


@pytest.fixture
def mgr(tmp_path):
    publisher = FramePublisher()
    m = SessionManager(
        PrefsStore(tmp_path / "g.json", tmp_path / "sessions"), publisher, session_cls=FakeSession
    )
    yield m
    m.shutdown()


def wait_for(cond, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    raise AssertionError("timed out")


def player(gid, speed):
    p = make_player(gid)
    p.n_views = np.array([2] * (NUM_KEYPOINTS - 1) + [4])
    vel = np.full((NUM_KEYPOINTS, 3), np.nan)
    vel[KP["left_hip"]] = vel[KP["right_hip"]] = [speed, 0, 0]
    p.keypoint_velocity_mps = vel
    return p


def test_states_follow_the_first_picture(mgr):
    st = mgr.start({"source": "demo"})
    assert st["state"] in ("starting", "live")
    wait_for(lambda: mgr.status()["state"] == "live")
    assert mgr.active and mgr.current_session_id == "20261127_120000"
    assert mgr.publisher.wait_frame(-1, 0.1)[1] is not None  # the picture reached the viewers


def test_starts_and_stops_are_counted_over_the_managers_whole_life(mgr):
    """What lets a backend that keeps itself tracking tell "somebody stopped it" from "it ended"."""
    assert (mgr.starts, mgr.stop_requests) == (0, 0)
    mgr.start({"source": "demo"})
    wait_for(lambda: mgr.status()["state"] == "live")
    mgr.stop()
    assert (mgr.starts, mgr.stop_requests) == (1, 1)
    mgr.stop()  # nothing is running: that is not a stop
    assert mgr.stop_requests == 1
    mgr.start({"source": "demo"})
    wait_for(lambda: mgr.status()["state"] == "live")
    assert (mgr.starts, mgr.stop_requests) == (2, 1)  # (a new session does not reset them)


def test_status_reflects_the_running_session(mgr):
    t = 4.37
    FakeSession.results = [
        FrameResult(0, 1.0, [player(1, 2.0)], [make_equipment((0, 0, 1), (3, 4, 0), tid=7)], []),
        FrameResult(
            1, t, [player(1, 2.0), player(2, float("nan"))], [make_equipment((0, 0, 1), (3, 4, 0), tid=7), make_equipment((1, 1, 0), tid=8, label="tennis racket")],
            [InteractionEvent(EventType.STRIKE, 1, t, 2, 7, "right_wrist", 0.2, 9.0)],
        ),
    ]  # fmt: skip
    mgr.start({"source": "demo"})
    wait_for(lambda: mgr.status()["frames"] == 2)
    st = mgr.status()
    assert (
        st["mode"] == "3d" and st["id"] == "20261127_120000" and st["elapsed_s"] == pytest.approx(t)
    )
    assert [p["id"] for p in st["players"]] == [1, 2]
    assert st["players"][0]["speed_mps"] == pytest.approx(2.0) and st["players"][0]["views"] == 4
    assert st["players"][1]["speed_mps"] is None  # NaN never reaches the browser
    assert st["players"][0]["color"].startswith("#") and len(st["players"][0]["color"]) == 7
    assert [(o["id"], o["label"]) for o in st["objects"]] == [
        (7, "sports ball"),
        (8, "tennis racket"),
    ]
    assert (
        st["objects"][0]["speed_mps"] == pytest.approx(5.0) and st["objects"][0]["observed"] is True
    )
    assert st["events"] == [
        {"t": 4.37, "type": "strike", "player": 2, "object": 7, "keypoint": "right_wrist"}
    ]
    assert st["cameras"]["camA"]["device"] == "/dev/video0" and st["cameras"]["camA"]["fps"] == 29.9
    assert st["fps"] == 24.5 and st["record_available"] and not st["recording"]


def test_2d_results_become_people_counts(mgr):
    from sportstrack.types import PersonDetection2D

    kp = np.zeros((NUM_KEYPOINTS, 3))
    person = PersonDetection2D("camA", 3, np.zeros(4), 0.9, kp)
    ball = EquipmentDetection2D("camA", "sports ball", np.zeros(4), 0.7)
    FakeSession.mode = "2d"
    FakeSession.results = [
        FrameResult2D(
            0,
            0.5,
            {
                "camA": CameraObservations2D([person, person], [ball]),
                "camB": CameraObservations2D([], []),
            },
        )
    ]
    mgr.start({"source": "demo", "mode": "2d"})
    wait_for(lambda: mgr.status()["frames"] == 1)
    st = mgr.status()
    assert st["mode"] == "2d" and st["people"] == {"camA": 2, "camB": 0} and st["players"] == []
    assert st["objects"] == [{"id": 1, "label": "sports ball", "speed_mps": None, "observed": True}]


def test_events_are_newest_first_and_capped(mgr):
    FakeSession.results = [
        FrameResult(
            i,
            float(i),
            [],
            [],
            [InteractionEvent(EventType.RELEASE, i, float(i), 1, 1, "left_ankle", 0.1, 5.0)],
        )
        for i in range(60)
    ]
    mgr.start({"source": "demo"})
    wait_for(lambda: mgr.status()["frames"] == 60)
    events = mgr.status()["events"]
    assert len(events) == 40 and events[0]["t"] == 59.0 and events[-1]["t"] == 20.0


def test_stop_returns_to_idle_and_remembers_the_session(mgr):
    FakeSession.results = [
        FrameResult(
            0,
            1.0,
            [player(1, 2.0)],
            [make_equipment((0, 0, 1))],
            [InteractionEvent(EventType.STRIKE, 0, 1.0, 1, 1, "left_wrist", 0.1, 4.0)],
        )
    ]
    mgr.start({"source": "demo"})
    wait_for(lambda: mgr.status()["frames"] == 1)
    assert mgr.status()["players"] and mgr.status()["events"]
    st = mgr.stop()
    assert st["state"] == "idle" and not mgr.active and mgr.current_session_id is None
    assert st["last_session_id"] == "20261127_120000"
    assert st["cameras"] == {} and st["mode"] is None and not st["recording"]  # nothing lingers
    assert st["players"] == [] and st["objects"] == [] and st["events"] == [] and st["people"] == {}
    assert mgr.publisher.wait_frame(-1, 0.1)[1] is None  # viewers get no stale picture
    assert mgr.stop()["state"] == "idle"  # stopping twice is harmless
    mgr.start({"source": "demo"})  # and a new session can start
    assert wait_for(lambda: len(FakeSession.instances) == 2)


def test_only_one_session_at_a_time(mgr):
    mgr.start({"source": "demo"})
    with pytest.raises(SessionConflictError, match="already running"):
        mgr.start({"source": "demo"})
    assert len(FakeSession.instances) == 1


def test_recording_switch_needs_a_running_session(mgr):
    with pytest.raises(SessionConflictError):
        mgr.set_recording(True)
    mgr.start({"source": "demo"})
    wait_for(lambda: mgr.status()["state"] == "live")
    assert mgr.set_recording(True)["recording"] is True
    assert mgr.set_recording(None)["recording"] is False  # toggles


def test_request_and_saved_settings_become_session_options(mgr, tmp_path):
    mgr.prefs.set_tracking({"runtime.workers": 3, "fusion.epipolar_max_dist_m": 0.3})
    rig = tmp_path / "rig.yaml"
    rig.write_text("cameras: []")
    mgr.start(
        {
            "source": "rig",
            "rig": str(rig),
            "mode": "3d",
            "record_overlay": False,
            "record_raw": True,
            "equipment": False,
        }
    )
    wait_for(lambda: FakeSession.instances)
    s = FakeSession.instances[0]
    assert (
        s.opts.rig == rig
        and s.opts.devices == []
        and not s.opts.demo
        and s.opts.mode == "3d"
        and s.opts.equipment is False
    )
    assert s.opts.install_signal_handlers is False and s.opts.out_dir == mgr.prefs.sessions_dir
    assert s.opts.frame_sinks and s.opts.on_result is not None
    assert (s.cfg.live.display, s.cfg.live.record_overlay, s.cfg.live.record_raw) == (
        "none",
        False,
        True,
    )
    assert (
        s.cfg.runtime.workers == 3 and s.cfg.fusion.epipolar_max_dist_m == 0.3
    )  # the personal tracking parameters
    mgr.stop()
    mgr.start({"source": "devices", "devices": ["/dev/video0", "2"], "demo_cameras": 3})
    wait_for(lambda: len(FakeSession.instances) == 2)
    s2 = FakeSession.instances[1]
    assert s2.opts.devices == ["/dev/video0", "2"] and s2.opts.rig is None and not s2.opts.demo


def test_bad_requests_never_start_a_session(mgr, tmp_path):
    for bad, message in [
        ({"source": "rig", "rig": str(tmp_path / "nope.yaml")}, "rig file not found"),
        ({"source": "devices"}, "at least one camera"),
        ({"nonsense": 1}, "unknown start options"),
    ]:
        with pytest.raises(ValueError, match=message):
            mgr.start(bad)
    assert mgr.state == "idle" and not FakeSession.instances


def test_start_errors_are_reported_and_recoverable(mgr):
    def refuse(session):
        raise LiveStartError(
            "only 0 of 2 cameras delivered frames within 15s (need 2). cam1: device busy"
        )

    FakeSession.behaviour = refuse
    mgr.start({"source": "demo"})
    wait_for(lambda: mgr.status()["state"] == "error")
    st = mgr.status()
    assert "device busy" in st["error"] and not mgr.active
    assert st["last_session_id"] == "20261127_120000"
    mgr.dismiss_error()
    assert mgr.status()["state"] == "idle" and mgr.status()["error"] is None

    def crash(session):
        raise RuntimeError("CUDA out of memory")

    FakeSession.behaviour = crash
    mgr.start({"source": "demo"})
    wait_for(lambda: mgr.status()["state"] == "error")
    assert "RuntimeError: CUDA out of memory" in mgr.status()["error"]
    FakeSession.behaviour = None
    mgr.start({"source": "demo"})  # a failed attempt does not block the next one
    wait_for(lambda: mgr.status()["state"] == "live")


def test_shutdown_stops_a_running_session(tmp_path):
    m = SessionManager(
        PrefsStore(tmp_path / "g.json", tmp_path / "s"), FramePublisher(), session_cls=FakeSession
    )
    m.start({"source": "demo"})
    wait_for(lambda: m.status()["state"] == "live")
    m.shutdown()
    assert not m.active and FakeSession.instances[0].stop_event.is_set()


def test_players_carry_what_the_field_map_needs(mgr):
    p = player(7, 3.0)
    p.team, p.predicted = 1, True
    p.root_filtered, p.root_velocity_mps = np.array([12.5, -3.0, 0.9]), np.array([2.0, 0.5, 0.0])
    ball = make_equipment((1.0, 2.0, 0.5), tid=3)
    ball.observed, ball.held_by = False, 7
    FakeSession.results = [FrameResult(0, 1.0, [p, player(8, 1.0)], [ball], [])]
    mgr.start({"source": "demo"})
    wait_for(lambda: mgr.status()["frames"] == 1)
    a, b = mgr.status()["players"]
    assert (a["x"], a["y"], a["vx"], a["vy"]) == (12.5, -3.0, 2.0, 0.5)
    assert a["team"] == 1 and a["predicted"] is True
    assert a["team_color"] != a["color"] and a["team_color"].startswith(
        "#"
    )  # the team's, not the ID's
    assert b["team"] is None and b["team_color"] == b["color"]  # no team known: own colour
    (o,) = mgr.status()["objects"]
    assert (o["x"], o["y"], o["z"], o["held_by"], o["observed"]) == (1.0, 2.0, 0.5, 7, False)


def test_demo_scene_reaches_the_session(mgr):
    mgr.start({"source": "demo", "demo_scene": "football", "demo_cameras": 6})
    wait_for(lambda: FakeSession.instances)
    assert FakeSession.instances[0].opts.demo_scene == "football"
    assert FakeSession.instances[0].opts.demo_cameras == 6
    mgr.stop()
    with pytest.raises(ValueError, match="demo_scene"):
        mgr.start({"source": "demo", "demo_scene": "cricket"})


def test_one_camera_can_be_shown_at_full_size(mgr):
    mgr.start({"source": "demo"})
    wait_for(lambda: FakeSession.instances and mgr.status()["state"] == "live")
    assert mgr.status()["focus"] is None
    assert mgr.set_focus("camA")["focus"] == "camA"
    assert FakeSession.instances[0].hub.focus == "camA"
    with pytest.raises(ValueError, match="no camera"):
        mgr.set_focus("camZ")
    assert mgr.status()["focus"] == "camA"  # a bad request changes nothing
    assert mgr.set_focus(None)["focus"] is None
    mgr.stop()
    with pytest.raises(SessionConflictError):
        mgr.set_focus("camA")
    assert mgr.status()["focus"] is None


def test_the_focus_picture_has_its_own_stream(mgr):
    mgr._on_focus_picture(np.zeros((4, 4, 3), np.uint8))
    seq, img = mgr.focus_publisher.wait_frame(-1, timeout=0.1)
    assert img is not None and seq >= 1
    assert mgr.publisher.wait_frame(-1, timeout=0.05)[1] is None  # the mosaic stream is separate


# ------------------------------------------------------------------------------- sources


def _registry(*infos):
    from sportstrack.live import SourceInfo, SourceRegistry

    world = [SourceInfo(i, i.upper(), "camera", f"/dev/video{n}") for n, i in enumerate(infos)]
    reg = SourceRegistry(discover=lambda: list(world))
    reg.refresh()
    reg.world = world
    return reg


@pytest.fixture
def smgr(tmp_path):
    reg = _registry("a", "b", "c")
    m = SessionManager(
        PrefsStore(tmp_path / "g.json", tmp_path / "sessions"),
        FramePublisher(),
        session_cls=FakeSession,
        sources=reg,
    )
    m.registry = reg
    yield m
    m.shutdown()
    reg.close()


def _running(m, **req):
    m.start({"record_overlay": False, **req})
    assert wait_for(lambda: FakeSession.instances and FakeSession.instances[0].out_dir is not None)
    return FakeSession.instances[0]


def test_a_session_starts_from_the_chosen_sources_that_are_connected(smgr):
    session = _running(smgr, source="sources", sources=["a", "c"], follow=False)
    assert session.opts.sources == {"a": "/dev/video0", "c": "/dev/video2"}
    assert session.opts.follow is False
    assert [s.id for s in session.opts.discover()] == ["a", "b", "c"]  # what is connected, live


def test_following_is_the_default_for_chosen_sources_and_always_on_for_everything(smgr):
    session = _running(smgr, source="sources", sources=["b"])
    assert session.opts.follow is True
    smgr.stop()
    FakeSession.instances.clear()
    session = _running(smgr, source="auto")
    assert session.opts.sources == {} and session.opts.follow is True and session.opts.devices == []


def test_sources_that_have_gone_since_the_dialog_was_opened_are_left_out_or_refused(smgr):
    smgr.registry.world[:] = [s for s in smgr.registry.world if s.id != "b"]
    smgr.registry.refresh()
    session = _running(smgr, source="sources", sources=["a", "b"])
    assert list(session.opts.sources) == ["a"]
    smgr.stop()
    with pytest.raises(ValueError, match="none of the chosen sources is connected"):
        smgr.start({"source": "sources", "sources": ["b"]})
    with pytest.raises(ValueError, match="choose at least one source"):
        smgr.start({"source": "sources", "sources": []})


def test_sources_need_a_registry(tmp_path):
    m = SessionManager(
        PrefsStore(tmp_path / "g.json", tmp_path / "s"), FramePublisher(), session_cls=FakeSession
    )
    with pytest.raises(ValueError, match="no source registry"):
        m.start({"source": "auto"})


def test_the_status_lists_only_connected_cameras_and_what_could_be_added(smgr):
    FakeSession.available = [
        type("A", (), {"id": "c", "name": "C", "kind": "camera", "detail": "usb"})()
    ]
    _running(smgr, source="sources", sources=["a"])
    st = smgr.status()
    assert list(st["cameras"]) == ["camA"] and st["follow"] is True
    assert st["available"] == [{"id": "c", "name": "C", "kind": "camera", "detail": "usb"}]
    assert smgr.source_ids() == ["camA"]
    assert smgr.source_frame("camA").shape == (6, 8, 3) and smgr.source_frame("zzz") is None


def test_sources_can_be_added_to_and_removed_from_the_running_session(smgr):
    session = _running(smgr, source="sources", sources=["a"])
    st = smgr.change_sources(add=["c"], remove=[])
    assert sorted(st["cameras"]) == ["c", "camA"]
    assert session.devices["c"] == "/dev/video2"
    st = smgr.change_sources(add=[], remove=["camA"])
    assert list(st["cameras"]) == ["c"]
    with pytest.raises(ValueError, match="'zzz' is not connected"):
        smgr.change_sources(add=["zzz"], remove=[])
    with pytest.raises(ValueError, match="already part"):
        smgr.change_sources(add=["c"], remove=[])


def test_changing_sources_needs_a_running_session(smgr):
    with pytest.raises(SessionConflictError, match="no session is running"):
        smgr.change_sources(add=["a"], remove=[])


def test_a_camera_in_full_view_that_leaves_sends_the_viewer_back_to_the_mosaic(smgr):
    session = _running(smgr, source="sources", sources=["a"])
    smgr.change_sources(add=["b"], remove=[])
    assert smgr.set_focus("b")["focus"] == "b"
    session.remove_source("b")
    assert smgr.status()["focus"] is None

"""A video file through the GUI: tracked frame by frame, the session ends by itself, and everything it
wrote is there to replay and download."""

import pytest

from sportstrack.gui import GuiServer, PrefsStore

from .live_helpers import make_clip, patch_detectors
from .test_gui_server import Client, wait_for


@pytest.fixture
def gui(tmp_path, monkeypatch):
    patch_detectors(monkeypatch)  # fake detectors (the files are read by the real OpenCV grabber)
    prefs = PrefsStore(tmp_path / "gui.json", tmp_path / "sessions")
    server = GuiServer(port=0, prefs=prefs)
    server.start()
    yield Client(server)
    server.stop()


def test_a_video_file_is_tracked_frame_by_frame_and_the_session_ends_by_itself(gui, tmp_path):
    clip = make_clip(tmp_path / "game.mp4", n=40, fps=30.0)
    status, body = gui.json("POST", "/api/sources", {"target": str(clip), "name": "Game"})
    assert status == 201 and "connected" in body["message"]
    status, body = gui.json(
        "POST",
        "/api/session/start",
        {"source": "sources", "sources": ["game"], "follow": True, "record_overlay": True},
    )
    assert status == 202
    # nobody presses Stop: the session finishes when the last frame of the file has been tracked
    wait_for(lambda: gui.get("/api/session")[1]["state"] == "idle", timeout=60)
    state = gui.get("/api/session")[1]
    assert state["error"] is None
    sid = state["last_session_id"]
    detail = gui.get(f"/api/sessions/{sid}")[1]
    kinds = {f["name"]: f["kind"] for f in detail["files"]}
    assert kinds["tracking.jsonl"] == "log" and kinds["tracking_game.jsonl"] == "source_log"
    analysis = wait_for(
        lambda: (
            (r := gui.get(f"/api/sessions/{sid}/analysis?wait=5")[1]).get("status") == "done" and r
        )
    )["analysis"]
    assert analysis["frames"] == 40  # every frame of the file
    assert analysis["t_end"] - analysis["t_start"] == pytest.approx(
        39 / 30.0, abs=0.05
    )  # video time
    assert gui.call("GET", f"/api/sessions/{sid}/video.jpg?t={analysis['t_start'] + 0.5}")[0] == 200
    status, _, body = gui.call("GET", f"/api/sessions/{sid}/files/tracking_game.jsonl")
    lines = body.decode().splitlines()
    assert status == 200 and len(lines) == 40 + 2  # header, 40 frames, end

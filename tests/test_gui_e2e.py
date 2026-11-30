"""Drives the real GUI in Chromium.  Skipped unless node + Playwright + a browser are available."""

import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from sportstrack.config import Config
from sportstrack.gui import GuiServer, PrefsStore
from sportstrack.live import LiveOptions, LiveSession, ProbeResult, SourceInfo, SourceRegistry

from .live_helpers import FakeCameras, patch_detectors, write_rolled_session

SCRIPT = Path(__file__).parent / "e2e" / "gui.e2e.cjs"


def _browser_available() -> bool:
    if shutil.which("node") is None:
        return False
    probe = "const {chromium}=require('playwright');(async()=>{const b=await chromium.launch();await b.close();})().then(()=>process.exit(0),()=>process.exit(1))"
    try:
        return (
            subprocess.run(["node", "-e", probe], capture_output=True, timeout=60).returncode == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


pytestmark = pytest.mark.skipif(
    not _browser_available(), reason="needs node with Playwright and Chromium"
)


def test_gui_in_a_real_browser(tmp_path, monkeypatch):
    sessions = tmp_path / "sessions"
    cfg = Config()
    cfg.live.display = "none"
    two_d = LiveSession(
        cfg,
        LiveOptions(
            out_dir=sessions,
            demo=True,
            demo_cameras=2,
            demo_players=2,
            mode="2d",
            max_frames=45,
            announce=lambda m: None,
            install_signal_handlers=False,
        ),
    )
    two_d.run()
    # a finished session whose overlay video went on in three files (cameras came and went)
    write_rolled_session(sessions / "20261003_100000")

    # The world the browser sees: cameras and streams that can be plugged in and out while it runs.
    # The browser test changes ``world.json``; the registry (what is listed) and the capture (what
    # the session reads) both look at it, exactly as the real thing looks at /dev/video* and the net.
    world = tmp_path / "world.json"

    def write_world(cameras, up=()):
        # replaced in one step: the server's threads read this file while the browser test changes it
        tmp = world.with_name(world.name + ".tmp")
        tmp.write_text(json.dumps({"cameras": cameras, "up": list(up)}))
        tmp.replace(world)

    write_world(
        [
            {"id": "video0", "name": "Fake Cam", "path": "/dev/video0", "usable": True},
            {
                "id": "video5",
                "name": "Locked cam",
                "path": "/dev/video5",
                "usable": False,
                "error": "permission denied (add your user to the 'video' group)",
            },
        ]
    )

    def state():
        # (the file is replaced in one step, so on POSIX it is always whole; elsewhere a reader can catch it mid-replace)
        for _ in range(100):
            try:
                return json.loads(world.read_text())
            except (json.JSONDecodeError, FileNotFoundError):
                time.sleep(0.01)
        return json.loads(world.read_text())

    def discover():
        return [
            SourceInfo(
                c["id"], c["name"], "camera", c["path"], usable=c["usable"], error=c.get("error"),
                detail="uvcvideo · usb-1",
            )
            for c in state()["cameras"]
        ]  # fmt: skip

    def check(target, kind):
        ok = target in state()["up"]
        return ok, (None if ok else "no route to host")

    cams = FakeCameras(
        fps=30.0,
        size=(128, 72),
        plugged_fn=lambda: (
            {c["path"] for c in state()["cameras"] if c["usable"]} | set(state()["up"])
        ),
    )
    cams.install(monkeypatch)
    patch_detectors(monkeypatch)  # a camera session gets scripted detectors: no models needed here
    monkeypatch.setattr(
        "sportstrack.gui.app.probe_source",
        lambda spec, settings, seconds=1.0: ProbeResult(True, (1280, 720), 30.0, 29.9),
    )

    class Grabber:  # the pictures behind "Preview"
        def __init__(self, spec, settings):
            pass

        def open(self):
            pass

        def read(self):  # a small scene: sky, grass and two people-shaped blocks
            img = np.full((180, 320, 3), (200, 170, 130), np.uint8)
            img[110:] = (90, 140, 90)
            cv2.rectangle(img, (90, 60), (112, 150), (60, 60, 200), -1)
            cv2.rectangle(img, (200, 70), (220, 150), (200, 90, 40), -1)
            return img

        def close(self):
            pass

    monkeypatch.setattr("sportstrack.gui.app.CvGrabber", Grabber)

    prefs = PrefsStore(tmp_path / "gui.json", sessions)
    registry = SourceRegistry(
        prefs.saved_sources(),
        discover=discover,
        check=check,
        on_saved_change=prefs.set_saved_sources,
        connected_every_s=0.3,
        disconnected_every_s=0.3,
    )
    registry.start(interval_s=0.3)
    server = GuiServer(port=0, prefs=prefs, sources=registry)
    server.start()
    shots = tmp_path / "shots"
    shots.mkdir()
    fixtures = {"session2d": two_d.out_dir.name, "rolled": "20261003_100000", "world": str(world)}
    try:
        proc = subprocess.run(
            ["node", str(SCRIPT), f"http://127.0.0.1:{server.port}", json.dumps(fixtures), str(shots)],
            capture_output=True, text=True, timeout=420,
        )  # fmt: skip
    finally:
        server.stop()
        registry.close()
    print(proc.stdout)
    assert proc.returncode == 0, f"browser test failed:\n{proc.stdout}\n{proc.stderr}"
    assert "steps passed" in proc.stdout and (shots / "replay.png").stat().st_size > 20_000

"""Drives the real GUI in Chromium.  Skipped unless node + Playwright + a browser are available."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sportstrack.config import Config
from sportstrack.gui import GuiServer, PrefsStore
from sportstrack.live import CaptureDevice, LiveOptions, LiveSession, ProbeResult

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

    devices = [
        CaptureDevice("/dev/video0", "Fake Cam", "uvcvideo", "usb-1", True),
        CaptureDevice(
            "/dev/video5",
            "",
            "",
            "",
            False,
            False,
            error="permission denied (add your user to the 'video' group)",
        ),
    ]
    monkeypatch.setattr(
        "sportstrack.gui.app.list_capture_devices",
        lambda include_unusable=False: devices if include_unusable else devices[:1],
    )
    monkeypatch.setattr(
        "sportstrack.gui.app.probe_source",
        lambda spec, settings, seconds=1.0: ProbeResult(True, (1280, 720), 30.0, 29.9),
    )

    class Grabber:
        def __init__(self, spec, settings):
            pass

        def open(self):
            pass

        def read(self):
            return np.full((72, 128, 3), 140, np.uint8)

        def close(self):
            pass

    monkeypatch.setattr("sportstrack.gui.app.CvGrabber", Grabber)

    server = GuiServer(port=0, prefs=PrefsStore(tmp_path / "gui.json", sessions))
    server.start()
    shots = tmp_path / "shots"
    shots.mkdir()
    try:
        proc = subprocess.run(
            ["node", str(SCRIPT), f"http://127.0.0.1:{server.port}", json.dumps({"session2d": two_d.out_dir.name}), str(shots)],
            capture_output=True, text=True, timeout=420,
        )  # fmt: skip
    finally:
        server.stop()
    print(proc.stdout)
    assert proc.returncode == 0, f"browser test failed:\n{proc.stdout}\n{proc.stderr}"
    assert "steps passed" in proc.stdout and (shots / "replay.png").stat().st_size > 20_000

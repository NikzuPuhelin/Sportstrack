"""``sportstrack sources`` and the source options of ``sportstrack live``."""

import json
import os
from types import SimpleNamespace

import pytest

from sportstrack.cli import main
from sportstrack.gui.prefs import PrefsStore
from sportstrack.live import SavedSource, SourceInfo

from .live_helpers import make_clip


@pytest.fixture
def config_home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    return tmp_path


def _registry_with(monkeypatch, cameras):
    """The registry the command builds, with these cameras and no real network."""
    from sportstrack.live import SourceRegistry

    real_init = SourceRegistry.__init__

    def init(self, saved=(), **kw):
        kw["discover"] = lambda: list(cameras)
        kw["check"] = lambda target, kind: (
            os.path.isfile(target) if kind == "file" else "door.local" in target,
            "no route to host",
        )
        real_init(self, saved, **kw)

    monkeypatch.setattr(SourceRegistry, "__init__", init)


def test_nothing_connected_says_so(config_home, monkeypatch, capsys):
    _registry_with(monkeypatch, [])
    assert main(["sources"]) == 1
    assert "Nothing is connected" in capsys.readouterr().err


def test_sources_lists_only_what_is_connected(config_home, monkeypatch, capsys, tmp_path):
    clip = make_clip(tmp_path / "match.mp4", n=5)
    PrefsStore().set_saved_sources(
        [
            SavedSource("door", "Front door", "rtsp://admin:secret@door.local/live"),
            SavedSource("garage", "Garage", "rtsp://garage.local/live"),
            SavedSource("match", "Match", str(clip.resolve())),
        ]
    )
    _registry_with(monkeypatch, [SourceInfo("video0", "Webcam", "camera", "/dev/video0")])
    assert main(["sources"]) == 0
    out = capsys.readouterr().out
    assert "Webcam" in out and "Front door" in out and "Match" in out
    assert "Garage" not in out  # nothing answers there: not listed
    assert "secret" not in out and "***@door.local" in out


def test_all_adds_the_saved_sources_that_are_not_connected(config_home, monkeypatch, capsys):
    PrefsStore().set_saved_sources([SavedSource("garage", "Garage", "rtsp://garage.local/live")])
    _registry_with(monkeypatch, [])
    assert main(["sources", "--all"]) == 0
    out = capsys.readouterr().out
    assert "Garage" in out and "no route to host" in out


def test_json_output_hides_credentials(config_home, monkeypatch, capsys):
    PrefsStore().set_saved_sources([SavedSource("door", "Door", "rtsp://u:p@door.local/live")])
    _registry_with(monkeypatch, [SourceInfo("video0", "Webcam", "camera", "/dev/video0")])
    assert main(["sources", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert [d["id"] for d in data] == ["video0", "door"]
    assert "u:p" not in json.dumps(data) and data[1]["target"] == "rtsp://***@door.local/live"


def test_live_can_use_the_saved_sources_and_can_stop_following(config_home, monkeypatch, tmp_path):
    seen = {}

    class Stub:
        def __init__(self, cfg, opts):
            seen["opts"] = opts

        def run(self):
            return SimpleNamespace(frames=0, wall_s=1.0, fps=0.0)

    monkeypatch.setattr("sportstrack.live.LiveSession", Stub)
    clip = make_clip(tmp_path / "match.mp4", n=5)
    PrefsStore().set_saved_sources([SavedSource("match", "Match", str(clip.resolve()))])
    assert main(["live", "--saved", "--no-follow", "--display", "none"]) == 0
    opts = seen["opts"]
    assert opts.follow is False
    assert [s.id for s in opts.discover()] == ["match"]  # the saved file counts as connected
    seen.clear()
    assert main(["live", "--display", "none"]) == 0
    assert seen["opts"].follow is None and seen["opts"].discover is None

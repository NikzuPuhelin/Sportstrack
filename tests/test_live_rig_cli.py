import json

import pytest
import yaml

from sportstrack.cli import main
from sportstrack.config import Config, ConfigError, config_from_dict, dump_config, load_config
from sportstrack.live import CaptureDevice, ProbeResult, load_live_rig
from sportstrack.synthetic import SyntheticScene


def _write(tmp_path, cameras, name="rig.yaml"):
    p = tmp_path / name
    p.write_text(yaml.safe_dump({"cameras": cameras}))
    return p


def test_live_rig_parses_devices_and_resolves_paths(tmp_path):
    rig = load_live_rig(
        _write(
            tmp_path,
            [
                {
                    "id": "a",
                    "device": "/dev/video0",
                    "calibration": "calib/a.json",
                    "latency_s": 0.03,
                },
                {"id": "b", "device": 2, "calibration": "calib/b.json"},
                {"id": "c", "device": "rtsp://10.0.0.5/live"},
                {"id": "d", "device": "clips/d.mp4"},
                {"id": "e", "device": "video4"},
            ],
        )
    )
    assert [c.device for c in rig.cameras][:3] == ["/dev/video0", "2", "rtsp://10.0.0.5/live"]
    assert rig.cameras[3].device == str((tmp_path / "clips" / "d.mp4").resolve())
    assert rig.cameras[0].calibration == str((tmp_path / "calib" / "a.json").resolve())
    assert rig.latencies() == {"a": 0.03, "b": 0.0, "c": 0.0, "d": 0.0, "e": 0.0}
    assert rig.sources()["b"].target == "/dev/video2" and rig.sources()["e"].v4l2
    assert not rig.calibrated  # c, d, e have no calibration
    with pytest.raises(ValueError, match="without a calibration"):
        rig.load_cameras()


def test_live_rig_calibrated_loads_models(tmp_path):
    scene = SyntheticScene(n_cameras=2, n_frames=5)
    entries = []
    for cid, cam in scene.cameras.items():
        cam.save(tmp_path / f"{cid}.json")
        entries.append({"id": cid, "device": "0", "calibration": f"{cid}.json"})
    entries[1]["device"] = "1"
    rig = load_live_rig(_write(tmp_path, entries))
    assert rig.calibrated and set(rig.load_cameras()) == {"cam1", "cam2"}
    single = load_live_rig(_write(tmp_path, entries[:1], "one.yaml"))
    assert not single.calibrated  # 3D needs at least two cameras


@pytest.mark.parametrize(
    "cameras, message",
    [
        ([], "no cameras"),
        ([{"id": "a"}], "needs 'id' and 'device'"),
        ([{"id": "a", "device": "0", "bogus": 1}], "unknown camera keys"),
        ([{"id": "a", "device": "0"}, {"id": "a", "device": "1"}], "duplicate"),
        (["just-a-string"], "mapping"),
    ],
)
def test_live_rig_validation(tmp_path, cameras, message):
    with pytest.raises(ValueError, match=message):
        load_live_rig(_write(tmp_path, cameras))


def test_shipped_live_rig_example_parses():
    from pathlib import Path

    rig = load_live_rig(Path(__file__).resolve().parents[1] / "configs" / "live_rig.example.yaml")
    assert len(rig.cameras) >= 2 and rig.cameras[0].device.startswith("/dev/video")


# ------------------------------------------------------------------------------- config


def test_live_config_defaults_roundtrip_and_validation():
    cfg = Config()
    assert (
        cfg.live.display == "auto"
        and cfg.live.http_host == "127.0.0.1"
        and cfg.live.fourcc == "MJPG"
    )
    assert (
        load_config(None) == cfg and yaml.safe_load(dump_config(cfg))["live"]["target_fps"] == 30.0
    )
    assert config_from_dict({"live": {"display": "http", "http_port": 0}}).live.http_port == 0
    for patch, msg in [
        ({"display": "tv"}, "live.display"),
        ({"target_fps": 0}, "live.target_fps"),
        ({"buffer_frames": 1}, "live.buffer_frames"),
        ({"max_skew_s": 0}, "live.max_skew_s"),
        ({"http_port": 70000}, "live.http_port"),
        ({"mosaic_tile_width": 10}, "live.mosaic_tile_width"),
    ]:
        with pytest.raises(ConfigError, match=msg):
            config_from_dict({"live": patch})
    with pytest.raises(ConfigError, match="unknown keys"):
        config_from_dict({"live": {"disply": "http"}})


# ------------------------------------------------------------------------------- CLI


def _patch_devices(monkeypatch, usable, hidden=()):
    def fake(paths=None, *, query=None, include_unusable=False):
        return [*usable, *hidden] if include_unusable else list(usable)

    monkeypatch.setattr("sportstrack.live.list_capture_devices", fake)


def test_cli_devices_without_cameras(capsys, monkeypatch):
    _patch_devices(monkeypatch, [])
    assert main(["devices"]) == 1
    assert "No video capture devices found" in capsys.readouterr().err
    assert main(["devices", "--json"]) == 1
    assert json.loads(capsys.readouterr().out) == []


def test_cli_devices_explains_permission_problems(capsys, monkeypatch):
    locked = CaptureDevice(
        "/dev/video0",
        "",
        "",
        "",
        False,
        False,
        error="permission denied (add your user to the 'video' group)",
    )
    _patch_devices(monkeypatch, [], hidden=[locked])
    assert main(["devices"]) == 1
    err = capsys.readouterr().err
    assert "cannot be opened" in err and "/dev/video0" in err and "video' group" in err


def test_cli_devices_lists_and_probes(capsys, monkeypatch):
    cam = CaptureDevice("/dev/video2", "Fake Cam", "uvcvideo", "usb-0000:00:14.0-2", True)
    _patch_devices(monkeypatch, [cam])
    assert main(["devices"]) == 0
    out = capsys.readouterr().out
    assert (
        "Fake Cam" in out and "uvcvideo" in out and "sportstrack live --devices /dev/video2" in out
    )

    monkeypatch.setattr(
        "sportstrack.live.probe_source",
        lambda spec, settings=None, seconds=1.0: ProbeResult(True, (1280, 720), 30.0, 29.7),
    )
    assert main(["devices", "--probe"]) == 0
    assert "OK 1280x720 @ 29.7 fps" in capsys.readouterr().out

    monkeypatch.setattr(
        "sportstrack.live.probe_source",
        lambda spec, settings=None, seconds=1.0: ProbeResult(False, error="device busy"),
    )
    assert main(["devices", "--probe"]) == 0
    assert "FAILED: device busy" in capsys.readouterr().out

    assert main(["devices", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["name"] == "Fake Cam"


def test_cli_live_demo_end_to_end(tmp_path, capsys):
    rc = main(
        ["live", "--demo", "--demo-cameras", "2", "--demo-players", "1", "--display", "none",
         "--max-frames", "20", "--out", str(tmp_path), "--no-subdir", "--record", "--csv"]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert rc == 0 and "mode: 3D" in out and "tracking log:" in out and "done: 20 frames" in out
    assert (tmp_path / "tracking.jsonl").exists() and list(tmp_path.glob("overlay_*.mp4"))
    assert main(["log", "info", str(tmp_path / "tracking.jsonl")]) == 0


def test_cli_live_reports_start_errors_with_exit_code_2(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("sportstrack.live.session.list_capture_devices", lambda **_: [])
    assert main(["live", "--out", str(tmp_path), "--display", "none"]) == 2
    assert "no video capture devices found" in capsys.readouterr().err
    assert main(["live", "--demo", "--fps", "-1", "--out", str(tmp_path)]) == 2
    assert "live.target_fps" in capsys.readouterr().err
    assert main(["live", "--config", str(tmp_path / "nope.yaml"), "--demo"]) == 2


def test_cli_live_overrides_reach_the_config(tmp_path):
    from sportstrack.cli import _apply_live_overrides, build_parser

    args = build_parser().parse_args(
        ["live", "--demo", "--display", "http", "--host", "0.0.0.0", "--port", "9000", "--fps", "15",
         "--width", "800", "--height", "600", "--capture-fps", "25", "--fourcc", "YUYV", "--codec", "MJPG",
         "--record", "--record-raw", "--workers", "3", "--pose-model", "p.pt", "--equipment-model", "e.pt"]
    )  # fmt: skip
    cfg = Config()
    _apply_live_overrides(cfg, args)
    live = cfg.live
    assert (live.display, live.http_host, live.http_port, live.target_fps) == (
        "http",
        "0.0.0.0",
        9000,
        15,
    )
    assert (live.capture_width, live.capture_height, live.capture_fps, live.fourcc) == (
        800,
        600,
        25,
        "YUYV",
    )
    assert live.overlay_codec == "MJPG" and live.record_overlay and live.record_raw
    assert (cfg.runtime.workers, cfg.pose.weights, cfg.equipment.weights) == (3, "p.pt", "e.pt")
    assert live.source_logs is True  # every source writes its tracking file unless told not to
    assert live.files_every_frame is True and cfg.equipment.every_n_frames == 1  # the defaults
    off = build_parser().parse_args(
        ["live", "--demo", "--no-source-logs", "--equipment-every", "3", "--files-like-cameras"]
    )
    cfg2 = Config()
    _apply_live_overrides(cfg2, off)
    assert cfg2.live.source_logs is False and cfg2.equipment.every_n_frames == 3
    assert cfg2.live.files_every_frame is False

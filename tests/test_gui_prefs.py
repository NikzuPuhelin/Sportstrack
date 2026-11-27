import json

import pytest

from sportstrack.config import Config
from sportstrack.gui.prefs import (
    TUNABLES,
    PrefsStore,
    StartDefaults,
    apply_overrides,
    cache_dir,
    coerce,
    config_dir,
    tunables_payload,
    validate_start,
)


@pytest.fixture
def store(tmp_path):
    return PrefsStore(tmp_path / "cfg" / "gui.json", tmp_path / "sessions")


def test_defaults_and_xdg_locations(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "c"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "k"))
    assert config_dir() == tmp_path / "c" / "replaymaster"
    assert cache_dir() == tmp_path / "k" / "replaymaster"
    s = PrefsStore(default_sessions_dir=tmp_path / "s")
    assert s.path == tmp_path / "c" / "replaymaster" / "gui.json"
    snap = s.snapshot()
    assert snap["sessions_dir"] == str((tmp_path / "s").resolve())
    assert snap["start"]["source"] == "demo" and snap["start"]["record_overlay"] is True
    assert snap["tracking"] == {} and not snap["sessions_dir_overridden"]


def test_every_tunable_maps_to_a_real_config_field_and_default_is_valid():
    cfg = Config()
    for t in TUNABLES:
        obj = cfg
        for part in t.key.split("."):
            obj = getattr(obj, part)
        assert coerce(t, obj) == obj, f"{t.key}: the shipped default must pass its own validation"
    keys = [t.key for t in TUNABLES]
    assert len(keys) == len(set(keys))
    payload = tunables_payload({})
    assert len(payload) == len(TUNABLES) and not any(p["modified"] for p in payload)
    assert {p["group"] for p in payload} >= {
        "Cameras",
        "Detection",
        "Fusion and filtering",
        "Events",
        "Performance",
    }


def test_settings_persist_across_restarts(tmp_path, store):
    store.set_tracking(
        {"fusion.epipolar_max_dist_m": 0.4, "pose.imgsz": 480, "equipment.use_sahi": True}
    )
    store.update(
        {
            "sessions_dir": str(tmp_path / "elsewhere"),
            "start": {"source": "devices", "devices": ["/dev/video0"], "mode": "2d"},
        }
    )
    again = PrefsStore(store.path, tmp_path / "sessions")
    assert again.tracking_overrides() == {
        "fusion.epipolar_max_dist_m": 0.4,
        "pose.imgsz": 480,
        "equipment.use_sahi": True,
    }
    snap = again.snapshot()
    assert snap["start"]["devices"] == ["/dev/video0"] and snap["start"]["mode"] == "2d"
    assert again.sessions_dir == tmp_path / "elsewhere"
    cfg = again.build_config()
    assert (
        cfg.fusion.epipolar_max_dist_m == 0.4 and cfg.pose.imgsz == 480 and cfg.equipment.use_sahi
    )
    assert cfg.export.overlays is False


def test_reset_to_default_with_null(store):
    store.set_tracking({"runtime.workers": 3})
    assert store.set_tracking({"runtime.workers": None}) == {}
    assert store.build_config().runtime.workers == 1
    payload = {p["key"]: p for p in tunables_payload(store.tracking_overrides())}
    assert payload["runtime.workers"]["value"] == 1 and not payload["runtime.workers"]["modified"]


@pytest.mark.parametrize(
    "key, value, message",
    [
        ("fusion.min_views", 1, "between"),
        ("fusion.min_views", 2.5, "whole number"),
        ("fusion.epipolar_max_dist_m", "far", "number"),
        ("fusion.epipolar_max_dist_m", float("nan"), "number"),
        ("fusion.epipolar_max_dist_m", True, "number"),
        ("pose.imgsz", 123, "choose one of"),
        ("pose.weights", "   ", "non-empty"),
        ("equipment.use_sahi", "yes", "true or false"),
        ("not.a.setting", 1, "unknown setting"),
    ],
)
def test_invalid_tracking_values_are_rejected_without_side_effects(store, key, value, message):
    store.set_tracking({"runtime.workers": 2})
    with pytest.raises(ValueError, match=message):
        store.set_tracking({key: value})
    assert store.tracking_overrides() == {"runtime.workers": 2}  # nothing half-applied


def test_overrides_are_validated_by_the_same_rules_as_the_cli(monkeypatch):
    from sportstrack.config import ConfigError
    from sportstrack.gui import prefs

    def boom(cfg):
        raise ConfigError("invalid configuration: nope")

    monkeypatch.setattr(prefs, "validate_config", boom)
    with pytest.raises(ValueError, match="invalid configuration: nope"):
        apply_overrides(Config(), {"runtime.workers": 2})


def test_start_defaults_validation():
    assert validate_start({}) == StartDefaults()
    ok = validate_start({"source": "rig", "rig": "/x/rig.yaml", "mode": "3d", "demo_cameras": 3})
    assert ok.source == "rig" and ok.demo_cameras == 3
    assert validate_start({"demo_scene": "football"}).demo_scene == "football"
    assert StartDefaults().demo_scene == "walk"
    for bad, message in [
        ({"source": "usb"}, "source must"),
        ({"mode": "4d"}, "mode must"),
        ({"source": "devices", "devices": []}, "at least one camera"),
        ({"source": "rig", "rig": " "}, "rig file"),
        ({"devices": "video0"}, "devices must"),
        ({"record_overlay": "yes"}, "true or false"),
        ({"demo_cameras": 1}, "demo_cameras"),
        ({"demo_players": 7}, "demo_players"),
        ({"demo_cameras": True}, "demo_cameras"),
        ({"demo_scene": "cricket"}, "demo_scene"),
        ({"surprise": 1}, "unknown start options"),
    ]:
        with pytest.raises(ValueError, match=message):
            validate_start(bad)


def test_prefs_update_validation(store):
    with pytest.raises(ValueError, match="unknown settings"):
        store.update({"colour": "red"})
    with pytest.raises(ValueError, match="folder path"):
        store.update({"sessions_dir": ""})
    with pytest.raises(ValueError, match="source must"):
        store.update({"start": {"source": "nope"}})
    assert store.snapshot()["start"]["source"] == "demo"


def test_corrupt_settings_file_is_set_aside_not_fatal(tmp_path):
    path = tmp_path / "gui.json"
    path.write_text("{ not json")
    s = PrefsStore(path, tmp_path / "sessions")
    assert s.tracking_overrides() == {}
    assert path.with_suffix(".json.bak").exists()
    s.set_tracking({"runtime.workers": 2})  # and it can be saved afterwards
    assert json.loads(path.read_text())["tracking"] == {"runtime.workers": 2}


def test_partially_valid_file_keeps_what_is_valid(tmp_path):
    path = tmp_path / "gui.json"
    path.write_text(json.dumps({
        "sessions_dir": str(tmp_path / "mine"),
        "start": {"source": "bogus"},
        "tracking": {"runtime.workers": 4, "fusion.min_views": 99, "nope": 1},
    }))  # fmt: skip
    s = PrefsStore(path, tmp_path / "sessions")
    assert s.sessions_dir == tmp_path / "mine"
    assert s.snapshot()["start"]["source"] == "demo"  # the invalid start block was ignored
    assert s.tracking_overrides() == {"runtime.workers": 4}


def test_launch_time_sessions_folder_override_is_not_saved(tmp_path, store):
    store.override_sessions_dir(tmp_path / "usb")
    snap = store.snapshot()
    assert store.sessions_dir == (tmp_path / "usb").resolve() and snap["sessions_dir_overridden"]
    assert snap["sessions_dir_saved"] == str((tmp_path / "sessions").resolve())
    store.update({"start": {"mode": "2d"}})
    assert json.loads(store.path.read_text())["sessions_dir"] == str(
        (tmp_path / "sessions").resolve()
    )

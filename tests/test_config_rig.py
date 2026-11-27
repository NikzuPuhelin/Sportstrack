from pathlib import Path

import pytest
import yaml

from sportstrack.config import Config, ConfigError, config_from_dict, dump_config, load_config
from sportstrack.rig import load_rig

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_shipped_default_yaml_matches_code_defaults():
    assert load_config(CONFIGS / "default.yaml") == Config()
    assert yaml.safe_load(dump_config(Config())) == Config().to_dict()


def test_spec_defaults():
    cfg = Config()
    assert cfg.pose.weights == "yolov8m-pose.pt" and cfg.pose.imgsz == 640
    assert cfg.pose.keypoint_conf_min == 0.5
    assert cfg.equipment.imgsz == 1280 and "sports ball" in cfg.equipment.labels
    assert cfg.fusion.epipolar_max_dist_m == 0.5
    assert cfg.filtering.max_gap_frames == 5


def test_partial_override_and_unknown_keys():
    cfg = config_from_dict({"pose": {"tracker": "bytetrack.yaml"}, "equipment": {"use_sahi": True}})
    assert cfg.pose.tracker == "bytetrack.yaml" and cfg.pose.imgsz == 640
    assert cfg.equipment.use_sahi is True
    with pytest.raises(ConfigError, match="unknown keys"):
        config_from_dict({"pose": {"tracker_name": "x"}})
    with pytest.raises(ConfigError, match="unknown keys"):
        config_from_dict({"poes": {}})
    with pytest.raises(ConfigError, match="mapping"):
        config_from_dict({"pose": [1, 2]})


def _rig(tmp_path, cameras, subdir="rigs"):
    p = tmp_path / subdir / "rig.yaml"
    p.parent.mkdir()
    p.write_text(yaml.safe_dump({"cameras": cameras}))
    return p


def test_rig_resolves_relative_paths(tmp_path):
    rig = load_rig(
        _rig(
            tmp_path,
            [
                {
                    "id": "a",
                    "video": "../v/a.mp4",
                    "calibration": "../c/a.json",
                    "sync_offset_s": 0.1,
                },
                {"id": "b", "video": "../v/b.mp4", "calibration": "../c/b.json"},
            ],
        )
    )
    assert [c.id for c in rig.cameras] == ["a", "b"]
    assert rig.cameras[0].video == str((tmp_path / "v" / "a.mp4").resolve())
    assert rig.cameras[0].sync_offset_s == 0.1 and rig.cameras[1].sync_offset_s == 0.0


def test_rig_validation(tmp_path):
    one = [{"id": "a", "video": "a.mp4", "calibration": "a.json"}]
    with pytest.raises(ValueError, match="at least two"):
        load_rig(_rig(tmp_path, one))
    dup = [*one, {"id": "a", "video": "b.mp4", "calibration": "b.json"}]
    with pytest.raises(ValueError, match="duplicate"):
        load_rig(_rig(tmp_path, dup, subdir="dup"))


def test_shipped_rig_example_parses():
    assert len(load_rig(CONFIGS / "rig.example.yaml").cameras) == 4

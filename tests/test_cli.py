import json

import pytest
import yaml

from sportstrack.cli import main
from sportstrack.config import Config, load_config


def test_demo_command_runs_and_reports(tmp_path, capsys):
    rc = main(["demo", "--out", str(tmp_path), "--frames", "30", "--no-overlays"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "unique player IDs" in out and "mpjpe_m" in out
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["frames"] == 30 and summary["unique_player_ids"] == 2


def test_init_config_roundtrips(tmp_path):
    target = tmp_path / "cfg.yaml"
    assert main(["init-config", "--out", str(target)]) == 0
    assert load_config(target) == Config()
    assert "pose" in yaml.safe_load(target.read_text())


def test_unknown_command_exits():
    with pytest.raises(SystemExit):
        main(["nope"])


def test_calibrate_extrinsics_command(tmp_path, scene, capsys):
    cam = scene.cameras["cam1"]
    cam.intrinsics.save(tmp_path / "intr.json")
    world = {
        f"p{i}": [x, y, z]
        for i, (x, y, z) in enumerate(
            [
                (-4, -3, 0),
                (4, -3, 0),
                (-4, 3, 0),
                (4, 3, 0),
                (0, 0, 0),
                (0, 3, 0),
                (2, 2, 1.0),
                (-2, 1, 0.9),
            ]
        )
    }
    pixels = {k: cam.project([v])[0].tolist() for k, v in world.items()}
    (tmp_path / "world.json").write_text(json.dumps(world))
    (tmp_path / "pix.json").write_text(json.dumps(pixels))
    rc = main([
        "calibrate-extrinsics", "--camera-id", "cam1", "--intrinsics", str(tmp_path / "intr.json"),
        "--landmarks", str(tmp_path / "world.json"), "--pixels", str(tmp_path / "pix.json"),
        "--out", str(tmp_path / "cam1.json"),
    ])  # fmt: skip
    assert rc == 0 and (tmp_path / "cam1.json").exists()
    assert "RMSE" in capsys.readouterr().out

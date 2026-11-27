import csv
import json

import numpy as np
import pytest

from sportstrack.config import Config, ExportConfig
from sportstrack.export import SCHEMA_VERSION, build_exporters, build_metadata
from sportstrack.skeleton import COCO_KEYPOINTS, KP, NUM_KEYPOINTS
from sportstrack.types import EventType, FrameResult, InteractionEvent

from .conftest import make_equipment, make_player


def _strict_json(text):
    def reject(constant):
        raise ValueError(f"non-standard JSON constant {constant}")

    return json.loads(text, parse_constant=reject)


def _result(i: int) -> FrameResult:
    kp = np.full((NUM_KEYPOINTS, 3), np.nan)
    kp[KP["nose"]] = [1.0, 2.0, 1.7]
    kp[KP["left_wrist"]] = [1.1, 2.0, 1.0]
    p = make_player(3, kp)
    p.joint_angles_deg = {"left_elbow": 120.0, "right_knee": float("nan")}
    p.joint_angular_velocity_dps = {"left_elbow": -15.5, "right_knee": float("nan")}
    p.keypoint_velocity_mps = np.full((NUM_KEYPOINTS, 3), np.nan)
    ev = (
        [InteractionEvent(EventType.STRIKE, i, i / 30, 3, 1, "left_wrist", 0.4, 11.0)]
        if i == 1
        else []
    )
    return FrameResult(i, i / 30, [p], [make_equipment([0.0, 1.0, 2.0], [1.0, 0.0, 0.0])], ev)


@pytest.fixture
def exported(tmp_path):
    meta = build_metadata(Config(), ["cam1", "cam2"], 30.0)
    exp = build_exporters(ExportConfig(formats=["json", "csv"]), tmp_path, meta)
    for i in range(3):
        exp.write(_result(i))
    exp.close()
    return tmp_path


def test_json_is_strict_valid_and_structured(exported):
    doc = _strict_json((exported / "tracking.json").read_text())
    assert doc["schema_version"] == SCHEMA_VERSION
    assert doc["metadata"]["keypoint_names"] == list(COCO_KEYPOINTS)
    assert doc["metadata"]["units"]["velocity"] == "m/s"
    assert len(doc["frames"]) == 3

    f = doc["frames"][1]
    p = f["players"][0]
    assert p["global_id"] == 3 and len(p["keypoints_xyz"]) == NUM_KEYPOINTS
    assert p["keypoints_xyz"][KP["nose"]] == [1.0, 2.0, 1.7]
    assert p["keypoints_xyz"][KP["left_ankle"]] == [None, None, None]  # NaN -> null
    assert p["joint_angles_deg"] == {"left_elbow": 120.0, "right_knee": None}
    assert f["equipment"][0]["speed_mps"] == 1.0
    assert f["events"][0]["type"] == "strike"
    assert doc["events"] == f["events"]


def test_csv_tables(exported):
    def rows(name):
        with open(exported / f"{name}.csv", newline="") as fh:
            return list(csv.DictReader(fh))

    players = rows("players")
    assert len(players) == 3 * 2  # two reconstructed keypoints per frame; NaN ones are skipped
    assert {r["keypoint"] for r in players} == {"nose", "left_wrist"}
    assert players[0]["global_id"] == "3" and players[0]["speed_mps"] == ""

    angles = rows("joint_angles")
    assert len(angles) == 3 and angles[0]["joint"] == "left_elbow"
    assert float(angles[0]["angular_velocity_dps"]) == -15.5

    eq = rows("equipment")
    assert len(eq) == 3 and float(eq[0]["vx"]) == 1.0 and eq[0]["observed"] == "1"

    ev = rows("events")
    assert len(ev) == 1 and ev[0]["type"] == "strike" and ev[0]["frame_index"] == "1"


def test_unknown_format_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="unknown export format"):
        build_exporters(ExportConfig(formats=["parquet"]), tmp_path, {})

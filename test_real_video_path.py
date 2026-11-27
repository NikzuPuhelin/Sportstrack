"""Integration: real video files + calibration JSON + rig YAML -> pipeline.

Only the neural networks are faked (the synthetic detectors read ground truth by frame index);
everything between the files on disk and the exported results is the production code path.
"""

import json

import cv2
import pytest
import yaml

from sportstrack.config import Config
from sportstrack.export import build_exporters, build_metadata
from sportstrack.ingest import SyncedVideoReader
from sportstrack.pipeline import TrackingPipeline, build_pipeline_from_rig
from sportstrack.rig import load_rig
from sportstrack.synthetic import (
    SyntheticEquipmentDetector,
    SyntheticPoseTracker,
    SyntheticScene,
    SyntheticScorer,
)


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """Render a synthetic scene to per-camera videos + calibration files + a rig YAML."""
    root = tmp_path_factory.mktemp("recording")
    scene = SyntheticScene(n_frames=40)
    cams = []
    for cid, cam in scene.cameras.items():
        cam.save(root / f"{cid}.json")
        vw = cv2.VideoWriter(
            str(root / f"{cid}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), scene.fps, cam.image_size
        )
        bg = scene.background(cid)
        for _ in range(scene.n_frames):
            vw.write(bg)
        vw.release()
        cams.append({"id": cid, "video": f"{cid}.avi", "calibration": f"{cid}.json"})
    rig = root / "rig.yaml"
    rig.write_text(yaml.safe_dump({"cameras": cams}))
    return scene, rig


def test_video_rig_pipeline_with_fake_detectors(recorded, tmp_path):
    scene, rig_path = recorded
    cfg = Config()
    cfg.export.overlays = False
    rig = load_rig(rig_path)
    cameras = rig.load_cameras()
    source = SyncedVideoReader(rig.cameras, cfg.sync)
    assert source.fps == pytest.approx(30.0) and len(source) >= 38

    exporter = build_exporters(cfg.export, tmp_path, build_metadata(cfg, list(cameras), source.fps))
    pipe = TrackingPipeline(
        cfg,
        cameras,
        source,
        {c: SyntheticPoseTracker(scene, c) for c in cameras},
        {c: SyntheticEquipmentDetector(scene, c) for c in cameras},
        exporter,
    )
    scorer = SyntheticScorer(scene)
    summary = pipe.run(on_frame=scorer.update)

    rep = scorer.report()
    assert summary.frames == len(source) >= 38
    assert summary.unique_player_ids == 2 and rep["id_switches"] == 0
    assert rep["mpjpe_m"] < 0.06
    doc = json.loads((tmp_path / "tracking.json").read_text())
    assert len(doc["frames"]) == summary.frames


def test_calibration_resolution_mismatch_fails_loudly(recorded, tmp_path):
    _, rig_path = recorded
    # Same videos, but one calibration claims a different resolution (e.g. calibrated at 1080p).
    bad = tmp_path / "cam1.json"
    d = json.loads((rig_path.parent / "cam1.json").read_text())
    d["image_size"] = [1920, 1080]
    bad.write_text(json.dumps(d))

    rig = yaml.safe_load(rig_path.read_text())
    rig["cameras"][0]["calibration"] = str(bad)
    for c in rig["cameras"]:
        c["video"] = str(rig_path.parent / c["video"])
        c["calibration"] = str(
            c["calibration"] if c["id"] == "cam1" else rig_path.parent / c["calibration"]
        )
    (tmp_path / "rig.yaml").write_text(yaml.safe_dump(rig))

    with pytest.raises(
        ValueError, match=r"cam1: video is 640x360 but its calibration is for 1920x1080"
    ):
        build_pipeline_from_rig(Config(), tmp_path / "rig.yaml", tmp_path / "out")


def test_missing_model_dependency_gives_actionable_error(recorded, tmp_path):
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match=r"sportstrack\[models\]"):
            build_pipeline_from_rig(Config(), recorded[1], tmp_path / "out")
    else:
        pytest.skip("ultralytics is installed; the real YOLO path is not exercised here")

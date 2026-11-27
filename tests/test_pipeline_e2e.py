import json

import cv2
import numpy as np
import pytest

from sportstrack.config import Config
from sportstrack.pipeline import TrackingPipeline, build_synthetic_pipeline
from sportstrack.synthetic import SyntheticScene, SyntheticScorer


def _cfg(**export):
    cfg = Config()
    cfg.export.overlays = False
    for k, v in export.items():
        setattr(cfg.export, k, v)
    return cfg


def _run(scene, tmp_path, cfg=None):
    scorer = SyntheticScorer(scene)
    pipe = build_synthetic_pipeline(cfg or _cfg(), scene, tmp_path)
    summary = pipe.run(on_frame=scorer.update)
    return summary, scorer.report()


def test_end_to_end_accuracy_and_id_stability(tmp_path):
    """Noise, keypoint dropout, missed ball detections, a crossover AND a local-tracker ID swap."""
    scene = SyntheticScene(
        n_players=2, n_cameras=4, n_frames=90, keypoint_dropout=0.05, ball_miss_prob=0.1,
        swap_ids_at={"cam1": 45},
    )  # fmt: skip
    summary, rep = _run(scene, tmp_path)

    assert summary.frames == 90
    assert summary.unique_player_ids == 2  # no spurious IDs created
    assert rep["id_switches"] == 0
    assert rep["player_detection_rate"] > 0.98
    assert rep["mpjpe_m"] < 0.05
    assert rep["ball_tracked_fraction"] > 0.9 and rep["ball_mean_err_m"] < 0.1
    assert summary.mean_reproj_error_px < 1.5
    assert summary.unique_equipment_tracks <= 2  # gap bridging keeps the ball on one track
    assert set(summary.stage_ms_mean) >= {"3a_pose", "4a_fuse_players", "5a_kinematics"}


def test_kinematics_are_physically_plausible(tmp_path):
    scene = SyntheticScene(n_players=2, n_cameras=4, n_frames=60)
    speeds, knees = [], []

    pipe = build_synthetic_pipeline(_cfg(), scene, tmp_path)
    pipe.run(on_frame=lambda r: [
        (speeds.append(p.root_speed_mps), knees.append(p.joint_angles_deg["left_knee"])) for p in r.players
    ])  # fmt: skip
    walking = 6.0 / ((scene.n_frames - 1) / scene.fps)  # m/s along x
    speeds = np.array(speeds)
    assert abs(np.nanmedian(speeds) - walking) < 0.3
    assert np.nanmax(speeds) < 4 * walking  # One-Euro keeps derivative spikes in check
    assert 140 < np.nanmedian(knees) <= 180


def test_outputs_are_written_and_consistent(tmp_path):
    scene = SyntheticScene(n_frames=30)
    summary, _ = _run(scene, tmp_path)
    doc = json.loads((tmp_path / "tracking.json").read_text())
    assert len(doc["frames"]) == summary.frames == 30
    assert doc["metadata"]["cameras"] == ["cam1", "cam2", "cam3", "cam4"]
    first = next(f for f in doc["frames"] if f["players"])
    assert len(first["players"][0]["keypoints_xyz"]) == 17
    for name in ("players", "joint_angles", "equipment", "events"):
        assert (tmp_path / f"{name}.csv").stat().st_size > 0


def test_overlay_videos_are_written(tmp_path):
    scene = SyntheticScene(n_frames=12)
    cfg = _cfg()
    cfg.export.overlays = True
    _run(scene, tmp_path, cfg)
    for cid in scene.cameras:
        cap = cv2.VideoCapture(str(tmp_path / f"overlay_{cid}.mp4"))
        assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 12
        ok, img = cap.read()
        assert ok and img.shape == (360, 640, 3)


def test_rerun_recording_is_written(tmp_path):
    pytest.importorskip("rerun")
    scene = SyntheticScene(n_frames=10)
    _run(scene, tmp_path, _cfg(viewer="rerun"))
    assert (tmp_path / "session.rrd").stat().st_size > 0


def test_three_players_three_cameras_stress(tmp_path):
    """Middle player passes between two parallel ones, seen from only three cameras."""
    scene = SyntheticScene(n_players=3, n_cameras=3, n_frames=90, keypoint_dropout=0.05)
    summary, rep = _run(scene, tmp_path)
    assert rep["id_switches"] <= 1
    assert rep["player_detection_rate"] > 0.9
    assert rep["mpjpe_m"] < 0.08


def test_pipeline_rejects_inconsistent_components(tmp_path, scene):
    from sportstrack.export import build_exporters
    from sportstrack.synthetic import SyntheticFrameSource, SyntheticPoseTracker

    cams = scene.cameras
    exporter = build_exporters(_cfg().export, tmp_path, {})
    exporter.close()
    with pytest.raises(ValueError, match="disagree"):
        TrackingPipeline(
            Config(), cams, SyntheticFrameSource(scene),
            {"cam1": SyntheticPoseTracker(scene, "cam1")}, {}, exporter,
        )  # fmt: skip

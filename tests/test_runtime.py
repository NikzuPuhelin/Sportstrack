import numpy as np
import pytest

from sportstrack.config import Config, ConfigError, config_from_dict
from sportstrack.export import build_exporters, build_metadata
from sportstrack.pipeline import CameraFailureError, TrackingPipeline, build_synthetic_pipeline
from sportstrack.synthetic import (
    SyntheticEquipmentDetector,
    SyntheticFrameSource,
    SyntheticPoseTracker,
    SyntheticScene,
)


def _cfg(**runtime):
    cfg = Config()
    cfg.export.overlays = False
    for k, v in runtime.items():
        setattr(cfg.runtime, k, v)
    return cfg


def _collect(cfg, scene, out):
    frames = []
    build_synthetic_pipeline(cfg, scene, out).run(
        on_frame=lambda r: frames.append(
            (r.frame_index, [(p.global_id, p.keypoints.copy()) for p in r.players],
             [(e.track_id, e.position.copy()) for e in r.equipment])
        )
    )  # fmt: skip
    return frames


def test_concurrent_cameras_give_identical_results(tmp_path):
    scene = SyntheticScene(n_players=2, n_cameras=4, n_frames=30)
    seq = _collect(_cfg(workers=1), scene, tmp_path / "a")
    par = _collect(_cfg(workers=4), scene, tmp_path / "b")
    assert len(seq) == len(par) == 30
    for (i, pa, ea), (j, pb, eb) in zip(seq, par, strict=True):
        assert i == j and [g for g, _ in pa] == [g for g, _ in pb]
        for (_, ka), (_, kb) in zip(pa, pb, strict=True):
            assert np.allclose(ka, kb, equal_nan=True)
        assert [t for t, _ in ea] == [t for t, _ in eb]


class FlakyPose:
    def __init__(self, inner, fail_frames):
        self.inner, self.fail_frames = inner, set(fail_frames)

    def track(self, frame):
        if frame.index in self.fail_frames:
            raise RuntimeError("simulated CUDA error")
        return self.inner.track(frame)


def _pipeline(scene, tmp_path, cfg, flaky_cam="cam1", fail_frames=()):
    cams = scene.cameras
    poses = {c: SyntheticPoseTracker(scene, c) for c in cams}
    poses[flaky_cam] = FlakyPose(poses[flaky_cam], fail_frames)
    return TrackingPipeline(
        cfg, cams, SyntheticFrameSource(scene), poses,
        {c: SyntheticEquipmentDetector(scene, c) for c in cams},
        build_exporters(cfg.export, tmp_path, build_metadata(cfg, list(cams), scene.fps)),
    )  # fmt: skip


def test_single_camera_glitches_do_not_kill_the_run(tmp_path, caplog):
    scene = SyntheticScene(n_players=2, n_cameras=4, n_frames=20)
    pipe = _pipeline(scene, tmp_path, _cfg(), fail_frames={5, 6, 12})
    summary = pipe.run()
    assert summary.frames == 20 and summary.unique_player_ids == 2
    assert "simulated CUDA error" in caplog.text


def test_persistent_camera_failure_aborts(tmp_path):
    scene = SyntheticScene(n_players=2, n_cameras=4, n_frames=20)
    pipe = _pipeline(scene, tmp_path, _cfg(max_camera_failures=3), fail_frames=set(range(2, 20)))
    with pytest.raises(CameraFailureError, match="cam1"):
        pipe.run()


def test_subframe_correction_is_a_noop_on_a_perfectly_sampled_scene(tmp_path):
    scene = SyntheticScene(n_players=2, n_cameras=4, n_frames=20)
    on, off = _cfg(), _cfg()
    off.sync.subframe_interpolation = False
    a = _collect(on, scene, tmp_path / "a")
    b = _collect(off, scene, tmp_path / "b")
    for (_, pa, _), (_, pb, _) in zip(a, b, strict=True):
        for (_, ka), (_, kb) in zip(pa, pb, strict=True):
            assert np.allclose(ka, kb, equal_nan=True)


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"fusion": {"min_views": 1}}, "min_views"),
        ({"fusion": {"epipolar_max_dist_m": 0}}, "epipolar_max_dist_m"),
        ({"filtering": {"gravity_mps2": -1}}, "gravity_mps2"),
        ({"runtime": {"workers": 0}}, "workers"),
        ({"export": {"formats": ["xml"]}}, "formats"),
        ({"export": {"viewer": "open3d"}}, "viewer"),
        ({"sync": {"subframe_max_alpha": 0.5}}, "subframe_max_alpha"),
    ],
)
def test_config_validation_rejects_nonsense(patch, message):
    with pytest.raises(ConfigError, match=message):
        config_from_dict(patch)

import numpy as np

from sportstrack.config import FusionConfig
from sportstrack.detection.reid import reid_distance
from sportstrack.fusion import (
    GlobalIdManager,
    PlayerFuser,
    keypoint_ray_cost,
    progressive_associate,
    ray_ray_distance,
)
from sportstrack.skeleton import NUM_KEYPOINTS
from sportstrack.synthetic import SyntheticPoseTracker
from sportstrack.types import CameraFrame, PersonDetection2D


def test_ray_ray_distance_cases():
    z = np.zeros(3)
    x, y = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    assert ray_ray_distance(z, x, z, y) == 0  # intersecting
    assert np.isclose(ray_ray_distance(z, x, np.array([0, 0, 1.0]), y), 1.0)  # skew, 1 m apart
    assert np.isclose(ray_ray_distance(z, x, np.array([0, 2.0, 0]), x), 2.0)  # parallel


def _dets(scene, frame):
    out = {}
    for cid in scene.cameras:
        f = CameraFrame(cid, frame, frame / scene.fps, np.zeros((2, 2, 3), np.uint8))
        out[cid] = SyntheticPoseTracker(scene, cid).track(f)
    return out


def test_keypoint_ray_cost_separates_same_and_different_people(scene):
    d = _dets(scene, 10)
    c1, c2 = scene.cameras["cam1"], scene.cameras["cam2"]
    # detections are ordered by player id in the synthetic tracker
    same = keypoint_ray_cost(c1, d["cam1"][0].keypoints, c2, d["cam2"][0].keypoints)
    other = keypoint_ray_cost(c1, d["cam1"][0].keypoints, c2, d["cam2"][1].keypoints)
    assert same < 0.1
    assert other > 0.5  # beyond the spec's 0.5 m epipolar gate


def test_keypoint_ray_cost_needs_common_keypoints(scene):
    d = _dets(scene, 10)
    kp = d["cam1"][0].keypoints.copy()
    kp[:, 2] = 0
    c1, c2 = scene.cameras["cam1"], scene.cameras["cam2"]
    assert keypoint_ray_cost(c1, kp, c2, d["cam2"][0].keypoints) == float("inf")


def test_player_fuser_groups_all_views_and_assigns_ids(scene):
    fuser = PlayerFuser(FusionConfig(), scene.cameras)
    players = fuser.fuse(_dets(scene, 10), 10 / scene.fps)
    assert [p.global_id for p in players] == [1, 2]
    assert all(len(p.source_tracks) == 4 for p in players)
    for p in players:
        assert np.isfinite(p.keypoints).all()
        assert (p.n_views == 4).all()


def test_progressive_associate_handles_missing_cameras():
    items = {"a": [1, 2], "b": [], "c": [10, 20]}
    # pair_cost(new_cam, new_item, existing_cam, existing_item): item 10 matches 1, 20 matches 2
    clusters = progressive_associate(
        items, lambda cn, new, ce, old: 0.0 if new == old * 10 else float("inf")
    )
    assert sorted(len(c) for c in clusters) == [2, 2]
    assert all(set(c) == {"a", "c"} for c in clusters)


# ------------------------------------------------------------------------- GlobalIdManager


def _det(cam, tid):
    return PersonDetection2D(cam, tid, np.zeros(4), 0.9, np.zeros((NUM_KEYPOINTS, 3)))


def _cluster(tid, cams=("c1", "c2")):
    return {c: _det(c, tid) for c in cams}


def test_ids_follow_geometry_when_local_tracker_swaps():
    m = GlobalIdManager(FusionConfig())
    a, b = np.array([0.0, 0, 0]), np.array([1.0, 0, 0])
    assert m.assign([_cluster(5), _cluster(6)], [a, b], 0.0) == [1, 2]
    assert m.assign([_cluster(5), _cluster(6)], [a + 0.05, b + 0.05], 1 / 30) == [1, 2]
    # Local tracker swaps its IDs at the crossover: positions continue, labels flip.
    assert m.assign([_cluster(6), _cluster(5)], [a + 0.1, b + 0.1], 2 / 30) == [1, 2]


def test_majority_vote_outweighs_single_swapped_camera():
    m = GlobalIdManager(FusionConfig())
    pos = [np.array([0.0, 0, 0]), np.array([0.6, 0, 0])]  # close together
    m.assign([_cluster(5, ("c1", "c2", "c3")), _cluster(6, ("c1", "c2", "c3"))], pos, 0.0)
    swapped = {"c1": _det("c1", 6), "c2": _det("c2", 5), "c3": _det("c3", 5)}
    ok = {"c1": _det("c1", 6), "c2": _det("c2", 6), "c3": _det("c3", 6)}
    # cluster 0 has 2 votes for gid 1 and 1 for gid 2 -> gid 1
    assert m.assign([swapped, ok], pos, 1 / 30) == [1, 2]


def test_spatial_reattachment_after_tracker_reset_and_new_ids():
    cfg = FusionConfig()
    m = GlobalIdManager(cfg)
    m.assign([_cluster(1)], [np.array([2.0, 2.0, 0])], 0.0)
    # tracker restarted: unseen local id, but the player is where the old ID left off
    assert m.assign([_cluster(99)], [np.array([2.1, 2.0, 0])], 0.4) == [1]
    # a player far from everyone gets a new ID
    assert m.assign(
        [_cluster(99), _cluster(50)], [np.array([2.1, 2.0, 0]), np.array([9.0, 9.0, 0])], 0.5
    ) == [1, 2]


def test_stale_ids_are_not_reattached():
    cfg = FusionConfig()
    m = GlobalIdManager(cfg)
    m.assign([_cluster(1)], [np.array([0.0, 0, 0])], 0.0)
    assert m.assign([_cluster(77)], [np.array([0.0, 0, 0])], cfg.id_max_age_s + 1.0) == [2]


def test_reid_distance_basics():
    v = np.array([1.0, 0, 0])
    assert reid_distance(v, v) == 0
    assert np.isclose(reid_distance(v, np.array([0, 1.0, 0])), 0.5)
    assert reid_distance(None, v) == 0.0

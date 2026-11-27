"""The track-first fuser on short stretches of the simulated football play."""

import numpy as np
import pytest

from sportstrack.config import Config
from sportstrack.evaluation import evaluate_tracks
from sportstrack.football import FootballPoseTracker, FootballScene
from sportstrack.fusion.track_fusion import TrackFuser
from sportstrack.types import CameraFrame

BLANK = np.zeros((9, 16, 3), np.uint8)


def run(scene, cfg=None, frames=None, hook=None):
    cfg = cfg or Config()
    fuser = TrackFuser(cfg.fusion, scene.cameras)
    pose = {cid: FootballPoseTracker(scene, cid) for cid in scene.cameras}
    out = []
    for f in range(frames or scene.n_frames):
        people = {
            cid: pose[cid].track(CameraFrame(cid, f, f / scene.fps, BLANK)) for cid in scene.cameras
        }
        if hook is not None:
            people = hook(f, people)
        out.append(fuser.fuse(people, f / scene.fps))
    return fuser, out


def truth(scene, frames):
    gt = scene.ground_truth()
    return [{**p, **o} for p, o in zip(gt["players"], gt["officials"], strict=True)][:frames]


def hypotheses(out):
    return [{p.global_id: p.root for p in frame} for frame in out]


@pytest.fixture(scope="module")
def short_play():
    scene = FootballScene(seed=1, duration_s=3.5)
    fuser, out = run(scene)
    return scene, fuser, out


def test_every_player_keeps_one_id_through_the_crowded_line_of_scrimmage(short_play):
    scene, _, out = short_play
    res = evaluate_tracks(truth(scene, len(out)), hypotheses(out), threshold=0.75, fps=scene.fps)
    assert res.idsw == 0
    assert res.fp <= 30  # a phantom lives a few tenths of a second before it is retired
    for stats in res.identities.values():
        assert stats.coverage > 0.95, stats  # at worst the first frame, before a track is confirmed
        assert stats.purity > 0.99


def test_no_phantom_players_are_left_over(short_play):
    scene, _, out = short_play
    gt = truth(scene, len(out))
    last = out[-1]
    assert len(last) <= 24
    for p in last:
        nearest = min(np.linalg.norm(np.asarray(v)[:2] - p.root[:2]) for v in gt[-1].values())
        assert nearest < 0.75, f"player {p.global_id} is {nearest:.1f} m from everybody"


def test_a_player_hidden_from_every_camera_is_predicted_and_keeps_his_id():
    scene = FootballScene(seed=1, duration_s=4.0)
    target, hidden = 5, range(70, 95)  # eight-tenths of a second, in the middle of the scrum

    def blind(f, people):
        if f not in hidden:
            return people
        return {
            cid: [d for d in dets if getattr(d, "gt_actor", None) != target]
            for cid, dets in people.items()
        }

    _, out = run(scene, hook=blind)
    gt = truth(scene, len(out))

    def id_at(f):
        ids = [
            p.global_id
            for p in out[f]
            if np.linalg.norm(p.root[:2] - np.asarray(gt[f][target])[:2]) < 0.75
        ]
        return ids[0] if ids else None

    before, after = id_at(60), id_at(100)
    assert before is not None and before == after
    for f in (75, 85):
        (p,) = [p for p in out[f] if p.global_id == before]
        assert p.predicted and p.n_views.max() == 0
        assert np.linalg.norm(p.root[:2] - np.asarray(gt[f][target])[:2]) < 1.5


def test_teams_are_clustered_by_jersey_colour():
    cfg = Config()
    cfg.fusion.team_clusters = 3  # offence, defence, officials
    scene = FootballScene(seed=0, duration_s=3.5)
    _, out = run(scene, cfg)
    gt = truth(scene, len(out))
    votes: dict[int, dict[int, int]] = {}
    for f in range(40, len(out)):
        for p in out[f]:
            g = min(gt[f], key=lambda a: np.linalg.norm(np.asarray(gt[f][a])[:2] - p.root[:2]))
            team = scene.team_of[g]
            votes.setdefault(team, {}).setdefault(p.team, 0)
            votes[team][p.team] += 1
    assert set(votes) == {0, 1, 2}
    for team, counts in votes.items():
        assert max(counts.values()) / sum(counts.values()) > 0.98, (team, counts)
    labels = {max(c, key=c.get) for c in votes.values()}
    assert len(labels) == 3  # three different groups, not one label for two teams


def test_both_fusion_modes_are_available(tmp_path):
    from sportstrack.fusion import PlayerFuser
    from sportstrack.pipeline import build_synthetic_pipeline
    from sportstrack.synthetic import SyntheticScene

    scene = SyntheticScene(n_players=1, n_cameras=3, n_frames=5)
    for mode, cls in (("tracks", TrackFuser), ("legacy", PlayerFuser)):
        cfg = Config()
        cfg.fusion.mode = mode
        pipe = build_synthetic_pipeline(cfg, scene, tmp_path / mode)
        assert type(pipe.player_fuser) is cls


def test_the_smallest_group_is_always_the_last_label_even_if_found_early():
    from types import SimpleNamespace

    from sportstrack.fusion.track_fusion import TrackFuser

    cfg = Config()
    cfg.fusion.team_clusters = 3
    fuser = TrackFuser(cfg.fusion, {})
    rng = np.random.default_rng(0)
    base = np.eye(4)[:3]  # three jersey colours

    def track_everybody(counts):
        fuser.tracks = {}
        for group, n in enumerate(counts):
            for _ in range(n):
                e = base[group] + 0.05 * rng.normal(size=4)
                fuser.tracks[len(fuser.tracks)] = SimpleNamespace(
                    embedding=e / np.linalg.norm(e), confirmed=True, hits=30, team=None, group=group
                )

    track_everybody(
        (2, 3, 3)
    )  # early on: a few players tracked, the "officials" group is not the smallest
    fuser._assign_teams(0.0)
    track_everybody((11, 11, 2))  # later: everybody is tracked
    fuser._assign_teams(2.5)
    labels = {g: {t.team for t in fuser.tracks.values() if t.group == g} for g in range(3)}
    assert all(len(v) == 1 for v in labels.values())  # each colour is one team
    assert labels[2] == {2}  # the two officials are the last label
    assert labels[0] != labels[1] and not (labels[0] | labels[1]) & {2}

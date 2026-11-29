"""The scene model: loading 2D and 3D logs, sampling at any time, cleaning, and scoring stretches of tracking."""

from itertools import pairwise

import numpy as np
import pytest

from sportstrack.aivideo import SceneError, clean_scene, load_scene
from sportstrack.aivideo.demo import football_scene, write_football_log
from sportstrack.aivideo.scene import (
    Person,
    ReplayScene,
    best_windows,
    clean_ball,
    fill_gaps,
    gate,
    score_window,
    score_windows,
    smooth,
    stitch_tracks,
)
from sportstrack.export import JsonlExporter
from sportstrack.types import Equipment3D, EventType, FrameResult, InteractionEvent, Player3D

from .aivideo_helpers import Spec, skeleton, spec_at, two_people, write_2d_log

K = 17


def blank_scene(n=60, fps=30.0, size=(640, 360), mode="2d"):
    return ReplayScene(mode, fps, size, np.arange(n) / fps, np.arange(n), [], None)


def person(pid, n, xy=None, conf=None):
    xy = np.full((n, K, 2), np.nan) if xy is None else xy
    return Person(pid, xy, np.ones((n, K)) * 0.9 if conf is None else conf, np.full((n, 4), np.nan))


# ------------------------------------------------------------------------------- loading


def test_a_2d_log_becomes_tracks_on_the_log_time_grid(tmp_path):
    ball = {f: (100.0 + 3 * f, 200.0 - f) for f in range(0, 60, 2)}
    log = write_2d_log(tmp_path / "t.jsonl", two_people(), ball=ball)
    sc = load_scene(log)
    assert (sc.mode, sc.fps, sc.size, sc.n_rows) == ("2d", 30.0, (640, 360), 60)
    assert [p.id for p in sc.people] == [1, 2] and sc.camera_id == "cam1"
    p1 = sc.person(1)
    assert p1.rows == (0, 59) and p1.complete().all()
    assert np.allclose(
        p1.xy[10], spec_at(two_people()[0], 10), atol=0.01
    )  # the skeleton as written
    assert np.allclose(
        p1.bbox[0],
        [
            p1.xy[0, :, 0].min() - 3,
            p1.xy[0, :, 1].min() - 3,
            p1.xy[0, :, 0].max() + 3,
            p1.xy[0, :, 1].max() + 3,
        ],
        atol=0.01,
    )
    assert (
        sc.ball is not None
        and np.allclose(sc.ball.xy[4], (112.0, 196.0))
        and np.isnan(sc.ball.xy[5]).all()
    )
    assert sc.ball.observed[4] and not sc.ball.observed[5]


def test_joints_the_detector_did_not_find_are_unknown(tmp_path):
    from sportstrack.types import CameraObservations2D, FrameResult2D, PersonDetection2D

    log = JsonlExporter(
        tmp_path / "t.jsonl", {"fps": 30.0}, mode="2d", cameras={"cam1": {"image_size": [640, 360]}}
    )
    kp = np.column_stack([skeleton(300, 300, 150), np.full(17, 0.9)])
    kp[[3, 4], 2] = 0.0  # ears not found
    kp[[3, 4], :2] = 0.0
    log.write(
        FrameResult2D(
            0,
            0.0,
            {
                "cam1": CameraObservations2D(
                    [PersonDetection2D("cam1", 7, np.array([200.0, 100, 400, 300]), 0.9, kp)]
                )
            },
        )
    )
    log.close()
    p = load_scene(tmp_path / "t.jsonl").person(7)
    assert np.isnan(p.xy[0, [3, 4]]).all() and np.isfinite(p.xy[0, [0, 1, 2]]).all()


def test_a_window_of_the_log(tmp_path):
    log = write_2d_log(tmp_path / "t.jsonl", two_people())
    sc = load_scene(log, start_s=1.0, end_s=1.5)
    assert sc.n_rows == 15 and sc.times[0] == pytest.approx(1.0) and sc.times[-1] < 1.5
    assert sc.frame_index[0] == 30
    with pytest.raises(SceneError, match="no frames between"):
        load_scene(log, start_s=50.0)


def test_a_camera_the_log_does_not_have_is_an_error_not_an_empty_scene(tmp_path):
    log = write_2d_log(tmp_path / "t.jsonl", two_people())
    assert load_scene(log, camera="cam1").n_rows == 60
    with pytest.raises(SceneError, match=r"no camera 'cam9'.*cam1"):
        load_scene(log, camera="cam9")


def test_a_file_that_is_not_a_tracking_log_is_a_scene_error_not_a_traceback(tmp_path):
    with pytest.raises(SceneError, match="cannot read"):
        load_scene(tmp_path / "missing.jsonl")
    junk = tmp_path / "junk.jsonl"
    junk.write_text("this is not json\n")
    with pytest.raises(SceneError):
        load_scene(junk)
    log = write_2d_log(tmp_path / "t.jsonl", two_people())
    with open(
        log, "a", encoding="utf-8"
    ) as fh:  # a log whose writer was killed half way through a line
        fh.write('{"type": "frame2d", "frame_index": 99, "timestamp_s": 3.3, "cam')
    assert load_scene(log).n_rows >= 60  # the whole frames are still usable


def test_the_size_of_a_live_log_without_one_is_inferred_from_what_was_seen(tmp_path):
    from sportstrack.types import CameraObservations2D, FrameResult2D, PersonDetection2D

    log = JsonlExporter(
        tmp_path / "t.jsonl", {"fps": 30.0}, mode="2d", cameras={"cam1": {"device": "/dev/video0"}}
    )
    kp = np.column_stack([skeleton(900, 600, 300), np.full(17, 0.9)])
    log.write(
        FrameResult2D(
            0,
            0.0,
            {
                "cam1": CameraObservations2D(
                    [PersonDetection2D("cam1", 1, np.array([700.0, 300, 1100, 610]), 0.9, kp)]
                )
            },
        )
    )
    log.close()
    assert load_scene(tmp_path / "t.jsonl").size == (
        1104,
        624,
    )  # rounded up to 16 from the extent seen


# ------------------------------------------------------------------------------- sampling


def test_sampling_between_frames_interpolates(tmp_path):
    sc = load_scene(write_2d_log(tmp_path / "t.jsonl", two_people()))
    a, b = spec_at(two_people()[0], 10), spec_at(two_people()[0], 11)
    snap = sc.sample(
        (float(sc.times[10]) + float(sc.times[11])) / 2
    )  # (the log's times are rounded to ms)
    person1 = next(p for p in snap.people if p.id == 1)
    assert np.allclose(person1.xy, (a + b) / 2, atol=0.01)
    assert np.allclose(
        sc.sample(float(sc.times[10])).people[0].xy, a, atol=0.01
    )  # on a frame: as measured


def test_the_tracking_says_nothing_about_times_outside_it(tmp_path):
    sc = load_scene(write_2d_log(tmp_path / "t.jsonl", two_people()))
    assert sc.sample(-1.0).people == [] and sc.sample(5.0).people == []
    assert len(sc.sample(sc.t_end).people) == 2


def test_no_bodies_are_drawn_across_a_hole_of_dropped_frames(tmp_path):
    sc = load_scene(
        write_2d_log(tmp_path / "t.jsonl", two_people(), drop_frames=set(range(20, 30)))
    )
    assert len(sc.sample(25.0 / 30.0).people) == 0  # the middle of the hole
    assert len(sc.sample(19.0 / 30.0).people) == 2 and len(sc.sample(30.0 / 30.0).people) == 2


def test_a_joint_known_in_only_one_frame_follows_the_nearer_one():
    sc = blank_scene(n=3)
    xy = np.full((3, K, 2), np.nan)
    xy[:, :, :] = 10.0
    xy[1, 0] = np.nan  # the nose is lost in the middle frame
    sc.people = [person(1, 3, xy)]
    near_first = sc.sample(0.4 / 30.0).people[0].xy[0]
    assert np.isfinite(near_first).all()
    xy2 = np.full((2, K, 2), 10.0)
    xy2[1, 0] = np.nan
    sc2 = blank_scene(n=2)
    sc2.people = [person(1, 2, xy2)]
    assert np.isfinite(
        sc2.sample(0.2 / 30.0).people[0].xy[0]
    ).all()  # nearer the first frame: known
    assert np.isnan(sc2.sample(0.8 / 30.0).people[0].xy[0]).all()  # nearer the second: unknown


def test_slicing_keeps_only_whoever_is_in_the_window(tmp_path):
    specs = [Spec(1, 0, 29, 100, 0, 300, 150), Spec(2, 30, 59, 300, 0, 300, 150)]
    sc = load_scene(write_2d_log(tmp_path / "t.jsonl", specs))
    first = sc.slice(0.0, 1.0)
    assert first.n_rows == 30 and [p.id for p in first.people] == [1]
    assert [p.id for p in sc.slice(1.0, 2.0).people] == [2]
    assert sc.slice(50.0, 60.0).n_rows == 0


# ------------------------------------------------------------------------------- cleaning


def test_unsure_joints_are_forgotten():
    n = 4
    sc = blank_scene(n)
    xy = np.full((n, K, 2), 5.0)
    conf = np.ones((n, K))
    conf[2, 7] = 0.1
    sc.people = [person(1, n, xy, conf)]
    gate(sc, 0.3)
    assert np.isnan(sc.people[0].xy[2, 7]).all() and np.isfinite(sc.people[0].xy[1, 7]).all()


def test_short_holes_are_bridged_and_long_ones_are_not():
    n = 40
    sc = blank_scene(n)
    xy = np.zeros((n, K, 2))
    xy[:, :, 0] = np.arange(n)[:, None] * 2.0  # moving right at 2 px per frame
    xy[10:13, 5] = np.nan  # 3 rows: bridged
    xy[20:32, 6] = np.nan  # 12 rows: not
    p = person(1, n, xy)
    p.conf[10:13, 5] = 0
    sc.people = [p]
    fill_gaps(sc, max_gap_s=0.25)  # 8 rows at 30 fps
    assert np.allclose(p.xy[10:13, 5, 0], [20.0, 22.0, 24.0]) and (p.conf[10:13, 5] > 0.3).all()
    assert np.isnan(p.xy[20:32, 6]).all()


def test_smoothing_removes_jitter_without_lag():
    n = 60
    rng = np.random.default_rng(0)
    truth = np.zeros((n, K, 2))
    truth[:, :, 0] = np.arange(n)[:, None] * 3.0
    truth[:, :, 1] = 50.0
    sc = blank_scene(n)
    p = person(1, n, truth + rng.normal(0, 1.5, truth.shape))
    sc.people = [p]
    before = float(np.abs(p.xy - truth).mean())
    smooth(sc, sigma_s=0.1)
    after = float(np.abs(p.xy[5:-5] - truth[5:-5]).mean())
    assert after < 0.6 * before  # the jitter is mostly gone ...
    assert (
        abs(float((p.xy[5:-5, :, 0] - truth[5:-5, :, 0]).mean())) < 0.05
    )  # ... and the motion is not delayed


def test_the_fragments_of_one_person_are_joined_but_two_people_are_not(tmp_path):
    specs = [
        Spec(1, 0, 29, 100, 2.0, 300, 150),
        Spec(2, 33, 59, 100, 2.0, 300, 150),  # the same person after a 3-frame loss, under a new ID
        Spec(3, 33, 59, 500, -1.0, 300, 150),  # somebody else appearing far away
        Spec(4, 0, 59, 300, 0.0, 200, 150),  # somebody present the whole time
    ]
    sc = load_scene(write_2d_log(tmp_path / "t.jsonl", specs))
    assert len(sc.people) == 4
    stitch_tracks(sc)
    ids = sorted(p.id for p in sc.people)
    assert ids == [1, 3, 4]
    merged = sc.person(1)
    assert merged.merged_ids == [2] and merged.rows == (0, 59)
    assert np.allclose(
        merged.xy[45], spec_at(specs[1], 45), atol=0.01
    )  # the later piece is in the joined track


def test_tracks_that_exist_at_the_same_time_are_never_joined(tmp_path):
    specs = [Spec(1, 0, 29, 100, 0, 300, 150), Spec(2, 20, 59, 110, 0, 300, 150)]
    sc = load_scene(write_2d_log(tmp_path / "t.jsonl", specs))
    stitch_tracks(sc)
    assert len(sc.people) == 2


def test_a_ball_that_jumps_about_keeps_only_its_believable_stretches(tmp_path):
    ball = {f: (100.0 + 4 * f, 200.0) for f in range(10, 30)}  # a steady run
    ball.update(
        {5: (600.0, 20.0), 33: (20.0, 300.0), 36: (580.0, 40.0)}
    )  # single sightings far away
    sc = load_scene(write_2d_log(tmp_path / "t.jsonl", two_people(), ball=ball))
    before = int(np.isfinite(sc.ball.xy[:, 0]).sum())
    clean_ball(sc)
    after = np.isfinite(sc.ball.xy[:, 0])
    assert (
        before == 23 and after.sum() == 20 and after[10:30].all() and not after[[5, 33, 36]].any()
    )


def test_the_trackers_own_predictions_are_not_sightings(tmp_path):
    ball = {f: (100.0 + 2 * f, 200.0) for f in range(10, 30)}
    sc = load_scene(
        write_2d_log(tmp_path / "t.jsonl", two_people(), ball=ball, ball_observed=False)
    )
    clean_ball(sc)
    assert not np.isfinite(sc.ball.xy[:, 0]).any()
    sc2 = load_scene(
        write_2d_log(tmp_path / "t2.jsonl", two_people(), ball=ball, ball_observed=False)
    )
    clean_ball(sc2, observed_only=False)
    assert np.isfinite(sc2.ball.xy[:, 0]).sum() == 20


def test_clean_scene_runs_every_step_and_says_so(tmp_path):
    sc = clean_scene(
        load_scene(
            write_2d_log(
                tmp_path / "t.jsonl", two_people(), ball={f: (50.0 + f, 100.0) for f in range(60)}
            )
        )
    )
    steps = sc.source["cleaned"]
    assert steps[0].startswith("gate") and any(s.startswith("stitch(2 -> 2") for s in steps)
    assert any(s.startswith("clean_ball") for s in steps) and steps[-1].startswith("smooth")


# ------------------------------------------------------------------------------- how good is a stretch?


def test_dense_tracking_scores_high_and_empty_or_tiny_scores_low(tmp_path):
    good = clean_scene(
        load_scene(
            write_2d_log(
                tmp_path / "g.jsonl", two_people(), ball={f: (50.0 + f, 100.0) for f in range(60)}
            )
        )
    )
    w = score_window(good, 0.0, 2.0)
    assert w.score > 0.8 and w.coverage == 1.0 and w.people == 2.0 and w.ball == 1.0
    tiny = [Spec(1, 0, 59, 300, 0, 300, 20)]  # 20 px tall in a 360 px picture
    bad = clean_scene(load_scene(write_2d_log(tmp_path / "b.jsonl", tiny)))
    assert score_window(bad, 0.0, 2.0).score < 0.6 * w.score
    empty = blank_scene()
    assert score_window(empty, 0.0, 1.0).score == 0.0


def test_windows_are_scored_and_the_best_ones_do_not_overlap(tmp_path):
    specs = [Spec(1, 0, 59, 100, 0, 300, 180), Spec(2, 60, 119, 300, 0, 300, 180)]
    sc = clean_scene(load_scene(write_2d_log(tmp_path / "t.jsonl", specs, n=120)))
    wins = score_windows(sc, 1.0)
    assert len(wins) > 4 and all(w.t1 - w.t0 == pytest.approx(1.0) for w in wins)
    best = best_windows(wins, 3)
    assert len(best) == 3 and all(a.t1 <= b.t0 for a, b in pairwise(best))
    assert best == sorted(best, key=lambda w: w.t0)


# ------------------------------------------------------------------------------- 3D


@pytest.fixture(scope="module")
def log3d(tmp_path_factory):
    return write_football_log(tmp_path_factory.mktemp("sim") / "tracking.jsonl", duration_s=2.0)


def test_a_3d_log_gives_world_tracks_teams_and_calibrated_cameras(log3d):
    sc = load_scene(log3d, sport="football")
    assert sc.mode == "3d" and sc.n_rows == 60 and len(sc.people) == 24
    assert sorted(sc.cameras) == [f"cam{i}" for i in range(1, 7)] and sc.camera_id == "cam1"
    assert {p.team for p in sc.people} == {0, 1, 2}
    p = sc.people[0]
    assert (
        p.xyz is not None and np.isfinite(p.xyz).all() and p.complete().sum() > 30
    )  # seen by cam1: projected
    assert sc.ball is not None and np.isfinite(sc.ball.xyz).all()
    snap = sc.sample(0.5)
    assert len(snap.people) == 24 and snap.ball.xyz is not None


def test_a_camera_without_calibration_is_refused(log3d):
    with pytest.raises(SceneError, match="no calibration for camera 'nope'"):
        load_scene(log3d, camera="nope")


def test_events_of_a_3d_log_are_kept_once(tmp_path):
    log = JsonlExporter(tmp_path / "t.jsonl", {"fps": 30.0}, mode="3d")
    kp = np.zeros((17, 3))
    ev = InteractionEvent(EventType.RELEASE, 1, 1 / 30, 7, 1, "right_wrist", 0.1, 12.0)
    for i in range(3):
        pl = Player3D(7, kp + i, np.ones(17), np.full(17, 3), np.zeros(17), team=0)
        ball = Equipment3D(1, "sports ball", np.array([1.0 * i, 0, 2]), np.zeros(3), True, 0.9)
        log.write(FrameResult(i, i / 30, [pl], [ball], [ev] if i == 1 else []))
    log.close()
    sc = load_scene(tmp_path / "t.jsonl")
    assert [(e.kind, e.player) for e in sc.events] == [("release", 7)]
    assert (
        sc.camera is None and np.isnan(sc.people[0].xy).all()
    )  # no calibration: no source picture


def test_the_football_scene_matches_what_the_log_says(log3d):
    demo, loaded = football_scene(duration_s=2.0), load_scene(log3d)
    a = np.stack([demo.person(p.id).xyz[30] for p in loaded.people])
    b = np.stack([p.xyz[30] for p in loaded.people])
    assert np.allclose(a, b, atol=0.01)

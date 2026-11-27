import numpy as np
import pytest

from sportstrack.config import Config
from sportstrack.evaluation import (
    class_report,
    evaluate_tracks,
    format_class,
    iou_distance,
    jitter_stats,
    load_ground_truth,
    read_mot_txt,
    save_ground_truth,
    summarise,
    tables_from_log,
    to_markdown,
    write_mot_txt,
)
from sportstrack.export import JsonlExporter, build_metadata
from sportstrack.types import FrameResult

from .conftest import make_equipment, make_player


def line(n, x0=0.0, speed=1.0, y=0.0, dt=1.0):
    return [np.array([x0 + speed * f * dt, y]) for f in range(n)]


def table(**tracks):
    """table(a=[pos per frame or None], b=...) -> track table with integer ids."""
    n = max(len(v) for v in tracks.values())
    return [
        {int(k[1:]): v[f] for k, v in tracks.items() if f < len(v) and v[f] is not None}
        for f in range(n)
    ]


def test_perfect_tracking():
    gt = table(a1=line(20), a2=line(20, y=5))
    r = evaluate_tracks(gt, gt, threshold=0.5, contact_dist=None)
    assert (r.idsw, r.fp, r.fn, r.fm) == (0, 0, 0, 0)
    assert r.mota == 1.0 and r.idf1 == 1.0 and r.motp == 0.0 and r.mt == 2 and r.ml == 0
    assert r.identities_fully_tracked == 2 and r.min_coverage == 1.0


def test_identity_switch():
    gt = table(a1=line(10))
    hyp = table(a7=line(10)[:5] + [None] * 5, a8=[None] * 5 + line(10)[5:])
    r = evaluate_tracks(gt, hyp, threshold=0.5, contact_dist=None)
    assert r.idsw == 1 and r.fn == 0 and r.fp == 0
    assert r.mota == pytest.approx(0.9)
    assert (r.idtp, r.idfp, r.idfn) == (5, 5, 5) and r.idf1 == pytest.approx(
        0.5
    )  # an ID that changes halfway is half right
    st = r.identities[1]
    assert (
        st.id_switches == 1
        and st.coverage == 1.0
        and st.purity == 0.5
        and st.hyp_ids == {7: 5, 8: 5}
    )
    sw = r.switches[0]
    assert (sw.frame, sw.gt_id, sw.old_hyp, sw.new_hyp) == (5, 1, 7, 8)
    assert r.identities_fully_tracked == 0  # covered, but not by one identity


def test_misses_and_fragmentation():
    gt = table(a1=line(10))
    hyp = table(a5=[p if not 3 <= f < 6 else None for f, p in enumerate(line(10))])
    r = evaluate_tracks(gt, hyp, threshold=0.5, contact_dist=None, fps=10.0)
    assert (r.fn, r.fp, r.idsw, r.fm) == (
        3,
        0,
        0,
        1,
    )  # the same id returning after a gap is a fragment, not a switch
    st = r.identities[1]
    assert st.longest_miss == 3 and st.coverage == pytest.approx(0.7) and st.fragments == 1
    assert st.to_dict(fps=10.0)["longest_miss_s"] == pytest.approx(0.3)
    assert r.mota == pytest.approx(0.7)


def test_false_positives_and_threshold():
    gt = table(a1=line(10))
    ghost = table(a9=line(10, y=50))
    hyp = [{**g, **h} for g, h in zip(gt, ghost, strict=True)]
    r = evaluate_tracks(gt, hyp, threshold=0.5, contact_dist=None)
    assert r.fp == 10 and r.fn == 0 and r.mota == pytest.approx(0.0)
    off = table(a3=[p + np.array([0.0, 0.4]) for p in line(10)])
    assert evaluate_tracks(gt, off, threshold=0.5, contact_dist=None).motp == pytest.approx(0.4)
    far = table(a3=[p + np.array([0.0, 0.6]) for p in line(10)])
    r = evaluate_tracks(gt, far, threshold=0.5, contact_dist=None)
    assert (r.matches, r.fn, r.fp) == (0, 10, 10) and r.ml == 1


def test_optimal_assignment_beats_greedy():
    gt = [{1: np.array([0.0, 0.0]), 2: np.array([0.9, 0.0])}]
    hyp = [{10: np.array([0.5, 0.0]), 11: np.array([1.2, 0.0])}]
    r = evaluate_tracks(gt, hyp, threshold=1.0, contact_dist=None)
    assert r.matches == 2  # greedy nearest-first would match only one pair


def test_a_valid_match_is_kept_even_when_another_hypothesis_gets_closer():
    gt = table(a1=[np.array([0.0, 0.0])] * 6)
    hyp = table(a1=[np.array([0.4, 0.0])] * 6, a2=[None] * 3 + [np.array([0.05, 0.0])] * 3)
    r = evaluate_tracks(gt, hyp, threshold=0.5, contact_dist=None)
    assert r.idsw == 0  # CLEAR-MOT continuity: no switch just because a closer hypothesis appears


def test_crossing_targets_with_and_without_swapping():
    n = 21
    a = [np.array([float(f), 0.0 + 0.1 * np.sin(f / 4)]) for f in range(n)]
    b = [np.array([float(n - 1 - f), 0.2]) for f in range(n)]
    gt = table(a1=a, a2=b)
    good = evaluate_tracks(gt, gt, threshold=0.5, contact_dist=1.0)
    assert good.idsw == 0 and good.contact_episodes == 1
    swapped = [{1: a[f] if f < 10 else b[f], 2: b[f] if f < 10 else a[f]} for f in range(n)]
    bad = evaluate_tracks(gt, swapped, threshold=0.5, contact_dist=1.0)
    assert bad.idsw == 2 and bad.idsw_in_contact == 2 and bad.idf1 < 0.8
    assert {s.gt_id for s in bad.switches} == {
        1,
        2,
    }  # both targets were handed to the wrong identity
    assert all(
        s.in_contact and s.nearest_gt_id in (1, 2) for s in bad.switches
    )  # right after they met
    far_apart = evaluate_tracks(
        table(a1=line(10), a2=line(10, y=30)),
        table(a1=line(5) + line(10)[5:]),
        threshold=0.5,
        contact_dist=1.0,
    )
    assert far_apart.contact_episodes == 0


def test_track_quality_classes():
    gt = table(a1=line(10), a2=line(10, y=3), a3=line(10, y=6))
    hyp = table(
        a1=line(10),
        a2=[p if f < 5 else None for f, p in enumerate(line(10, y=3))],
        a3=[line(10, y=6)[0]] + [None] * 9,
    )
    r = evaluate_tracks(gt, hyp, threshold=0.5, contact_dist=None)
    assert (r.mt, r.pt, r.ml) == (1, 1, 1)
    assert r.min_coverage == pytest.approx(0.1)


def test_unequal_lengths_and_empty_inputs():
    with pytest.raises(ValueError, match="frames"):
        evaluate_tracks([{}], [{}, {}], threshold=1.0)
    r = evaluate_tracks([{}, {}], [{}, {}], threshold=1.0, contact_dist=None)
    assert r.mota == 1.0 and r.idf1 == 1.0 and r.identities == {}
    only_hyp = evaluate_tracks([{}], [{1: np.zeros(2)}], threshold=1.0, contact_dist=None)
    assert only_hyp.fp == 1 and only_hyp.num_gt == 0


def test_box_tracking_with_iou():
    box = lambda x: np.array([x, 10.0, x + 40, 110.0])  # noqa: E731
    gt = [{1: box(100 + 3 * f)} for f in range(10)]
    near = [{5: box(104 + 3 * f)} for f in range(10)]
    r = evaluate_tracks(gt, near, threshold=0.5, distance=iou_distance, contact_dist=None)
    assert r.matches == 10 and 0 < r.motp < 0.2
    moved = [{5: box(300 + 3 * f)} for f in range(10)]
    assert (
        evaluate_tracks(gt, moved, threshold=0.5, distance=iou_distance, contact_dist=None).matches
        == 0
    )
    d = iou_distance(
        np.array([[0, 0, 10, 10.0]]),
        np.array([[0, 0, 10, 10.0], [5, 0, 15, 10.0], [20, 20, 30, 30.0]]),
    )
    assert d[0].tolist() == pytest.approx([0.0, 1 - 50 / 150, 1.0])


def test_motchallenge_and_ground_truth_files_round_trip(tmp_path):
    boxes = [
        {1: np.array([10.0, 20, 50, 120]), 2: np.array([200.0, 30, 240, 130])},
        {1: np.array([12.0, 21, 52, 121])},
        {},
    ]
    write_mot_txt(tmp_path / "t.txt", boxes)
    assert (
        len(read_mot_txt(tmp_path / "t.txt")) == 2
    )  # trailing empty frames are invisible in the file...
    back = read_mot_txt(tmp_path / "t.txt", num_frames=3)  # ...so the caller states the length
    assert len(back) == 3 and set(back[0]) == {1, 2} and back[2] == {}
    assert np.allclose(back[1][1], [12, 21, 52, 121])
    (tmp_path / "w.txt").write_text("1,1,0,0,10,10,0,1,1,1\n1,2,0,0,10,10,1,1,1,1\n")
    assert set(read_mot_txt(tmp_path / "w.txt", min_conf=0.5)[0]) == {
        2
    }  # conf 0 = "ignore" in MOTChallenge

    classes = {
        "players": [
            {1: np.array([0.0, 1, 2]), 2: np.array([3.0, 4, 5])},
            {1: np.array([0.5, 1, 2])},
        ],
        "ball": [{}, {1: np.array([1.0, 1, 1])}],
    }
    save_ground_truth(tmp_path / "gt.json", classes, fps=25.0, meta={"seed": 3})
    got, fps, meta = load_ground_truth(tmp_path / "gt.json")
    assert fps == 25.0 and meta == {"seed": 3} and set(got) == {"players", "ball"}
    assert np.allclose(got["players"][0][2], [3, 4, 5]) and got["ball"][0] == {}
    (tmp_path / "other.json").write_text("{}")
    with pytest.raises(ValueError, match="not a sportstrack"):
        load_ground_truth(tmp_path / "other.json")


# ------------------------------------------------------------------------------- smoothness


def _matched(n, noise, seed=0, bias=0.0, fps=30.0):
    rng = np.random.default_rng(seed)
    truth = [np.array([0.05 * f, 0.0]) for f in range(n)]
    est = [t + np.array([bias, 0.0]) + rng.normal(0, noise, 2) for t in truth]
    return table(a1=truth), table(a1=est)


def test_jitter_separates_noise_from_bias():
    gt, hyp = _matched(300, noise=0.0, bias=0.2)
    j = jitter_stats(
        evaluate_tracks(gt, hyp, threshold=1.0, contact_dist=None), fps=30.0, max_speed=12.0
    )[1]
    assert j.rmse == pytest.approx(0.2) and j.jitter < 1e-9  # a constant offset is not jitter
    gt, hyp = _matched(600, noise=0.03, seed=1)
    j = jitter_stats(
        evaluate_tracks(gt, hyp, threshold=1.0, contact_dist=None), fps=30.0, max_speed=12.0
    )[1]
    assert j.jitter == pytest.approx(0.03 * np.sqrt(2), rel=0.15)  # 2D noise of 3 cm per axis
    assert j.jump_frames == 0


def test_impossible_jumps_are_counted():
    gt, hyp = _matched(100, noise=0.0)
    hyp[50] = {1: hyp[50][1] + np.array([3.0, 0.0])}  # a 3 m teleport in one frame (90 m/s)
    r = evaluate_tracks(gt, hyp, threshold=5.0, contact_dist=None)
    j = jitter_stats(r, fps=30.0, max_speed=12.0)[1]
    assert j.jump_frames == 2 and j.max_step_speed == pytest.approx(
        3.05 * 30, rel=0.05
    )  # out and back


def test_reported_speed_is_compared_with_the_truth():
    gt, hyp = _matched(120, noise=0.0)
    true_speed = [{1: 1.5} for _ in range(120)]
    reported = [{1: 1.5 + (4.0 if f % 20 == 0 else 0.05)} for f in range(120)]
    r = evaluate_tracks(gt, hyp, threshold=1.0, contact_dist=None)
    j = jitter_stats(r, fps=30.0, max_speed=12.0, speed_hyp=reported, speed_true=true_speed)[1]
    assert j.speed_spikes == 6 and j.speed_frames == 120
    assert j.speed_rmse == pytest.approx(np.sqrt((6 * 4.0**2 + 114 * 0.05**2) / 120))
    s = summarise({1: j})
    assert s["speed_spikes"] == 6 and s["jitter_median"] == pytest.approx(0.0, abs=1e-9)
    assert summarise({}) == {}


def test_reports_name_the_problem_identities():
    gt = table(a1=line(10), a2=line(10, y=0.3))
    swapped = [
        {1: gt[f][1] if f < 5 else gt[f][2], 2: gt[f][2] if f < 5 else gt[f][1]} for f in range(10)
    ]
    r = evaluate_tracks(
        gt, swapped, threshold=0.25, contact_dist=1.0, fps=10.0
    )  # the targets are 0.3 m apart
    rep = class_report("players", r, jitter_stats(r, fps=10.0, max_speed=12.0))
    text = format_class(rep)
    assert "== players ==" in text and "ID switches 2 (2 while in contact" in text
    assert "switch @frame 5" in text and "[contact]" in text
    assert rep["per_identity"][0]["smoothness"]["gt_id"] == 1
    md = to_markdown("Football", [rep], {"seed": 0})
    assert md.startswith("# Football") and "| players | 2 |" in md and "**seed:** 0" in md


def test_tables_come_straight_from_a_tracking_log(tmp_path):
    def frame(i):
        p = make_player(3)
        p.keypoints[:, :] = np.nan
        from sportstrack.skeleton import KP

        p.keypoints[KP["left_hip"]] = [i * 0.1, 1.0, 1.0]
        p.keypoints[KP["right_hip"]] = [i * 0.1, 1.2, 1.0]
        return FrameResult(
            i, i / 30, [p, make_player(9)], [make_equipment((i * 0.5, 0, 2), tid=4)], []
        )

    w = JsonlExporter(tmp_path / "t.jsonl", build_metadata(Config(), ["c"], 30.0))
    for i in range(5):
        w.write(frame(i))
    w.close()
    tables, _speeds, times = tables_from_log(tmp_path / "t.jsonl")
    assert len(tables["players"]) == 5 and set(tables["players"][2]) == {
        3
    }  # player 9 has no reconstructed root
    assert np.allclose(tables["players"][2][3], [0.2, 1.1, 1.0]) and np.allclose(
        tables["equipment"][4][4], [2.0, 0, 2]
    )
    assert times[1] == pytest.approx(1 / 30, abs=1e-4)

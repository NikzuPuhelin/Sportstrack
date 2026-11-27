import numpy as np
import pytest

from sportstrack.evaluation import diagnose, format_diagnosis

FPS = 30.0


def table(tracks: dict[int, tuple[int, np.ndarray]], frames: int) -> list[dict[int, np.ndarray]]:
    """``tracks[id] = (first_frame, positions)`` -> track table."""
    out: list[dict[int, np.ndarray]] = [{} for _ in range(frames)]
    for tid, (f0, pos) in tracks.items():
        for k, p in enumerate(pos):
            if 0 <= f0 + k < frames:
                out[f0 + k][tid] = p
    return out


def line(start, vel, n):
    t = np.arange(n)[:, None] / FPS
    return np.asarray(start, float) + t * np.asarray(vel, float)


def test_two_people_passing_each_other_are_not_suspicious():
    a, b = line([-3, 0], [3, 0], 120), line([3, 0.4], [-3, 0], 120)
    d = diagnose(table({1: (0, a), 2: (0, b)}, 120), fps=FPS)
    assert d.summary["possible_id_swaps"] == 0 and d.summary["possible_fragmentations"] == 0


def test_ids_exchanged_in_a_crossing_are_flagged():
    a, b = line([-3, 0], [3, 0], 120), line([3, 0.4], [-3, 0], 120)
    swapped_a = np.vstack([a[:32], b[32:]])  # as they cross, ID 1 jumps to where B is going
    swapped_b = np.vstack([b[:32], a[32:]])
    d = diagnose(table({1: (0, swapped_a), 2: (0, swapped_b)}, 120), fps=FPS)
    swaps = [s for s in d.suspects if s.kind == "swap"]
    assert len(swaps) == 1 and set(swaps[0].ids) == {1, 2}
    assert 0.9 < swaps[0].time_s < 1.3  # around the crossing


def test_a_person_who_gets_a_new_id_is_a_fragmentation():
    run = line([0, 0], [4, 0], 120)
    d = diagnose(table({1: (0, run[:50]), 2: (56, run[56:])}, 120), fps=FPS)  # gap of 5 frames
    frags = [s for s in d.suspects if s.kind == "fragmentation"]
    assert [tuple(s.ids) for s in frags] == [(1, 2)]
    far = diagnose(
        table({1: (0, run[:50]), 2: (56, run[56:] + np.array([0.0, 15.0]))}, 120), fps=FPS
    )
    assert far.summary["possible_fragmentations"] == 0  # a different person across the field


def test_flicker_gaps_jumps_and_jitter_are_reported():
    rng = np.random.default_rng(0)
    smooth = line([0, 0], [2, 0], 90)
    shaky = smooth + rng.normal(0, 0.1, smooth.shape)
    gappy = np.vstack([smooth[:30], smooth[40:]])
    gap_frames = list(range(30)) + list(range(40, 90))
    tables = table({1: (0, smooth), 2: (0, shaky)}, 90)
    for k, f in enumerate(gap_frames):
        tables[f][3] = gappy[k] + [0, 5]
    tables[10][4] = np.array([9.0, 9.0])  # a one-frame ghost
    jumpy = smooth + np.array([0.0, -5.0])
    jumpy[45:] += np.array([6.0, 0.0])  # teleports 6 m in one frame
    for f in range(90):
        tables[f][5] = jumpy[f]
    d = diagnose(tables, fps=FPS, max_speed=12.0)
    assert d.tracks[2]["jitter"] > 5 * d.tracks[1]["jitter"]
    assert d.tracks[3]["gaps"] == 1 and d.tracks[3]["longest_gap_s"] == pytest.approx(
        10 / FPS, abs=0.02
    )
    assert d.summary["short_lived_tracks"] == 1 and d.summary["short_lived_ids"] == [4]
    assert d.tracks[5]["jump_frames"] == 1 and d.summary["jump_frames"] == 1


def test_predicted_frames_are_counted():
    a = line([0, 0], [1, 0], 60)
    predicted = [{1: f >= 40} for f in range(60)]
    d = diagnose(table({1: (0, a)}, 60), fps=FPS, predicted=predicted)
    assert d.tracks[1]["predicted_share"] == pytest.approx(20 / 60, abs=0.01)
    assert "extrapolated" in format_diagnosis(d)


def test_the_report_is_json_ready_and_readable():
    import json

    a, b = line([-3, 0], [3, 0], 90), line([3, 0.4], [-3, 0], 90)
    d = diagnose(
        table({1: (0, np.vstack([a[:32], b[32:]])), 2: (0, np.vstack([b[:32], a[32:]]))}, 90),
        fps=FPS,
    )
    blob = json.loads(json.dumps(d.to_dict()))
    assert blob["summary"]["possible_id_swaps"] == 1 and blob["suspects"][0]["kind"] == "swap"
    text = format_diagnosis(d, title="people")
    assert "no ground truth" in text and "swap" in text


def test_identity_churn_counts_ids_beyond_those_present_at_once():
    run = line([0, 0], [4, 0], 120)
    healthy = diagnose(table({1: (0, run), 2: (0, run + np.array([0.0, 3.0]))}, 120), fps=FPS)
    assert (
        healthy.summary["identity_churn"] == 0 and healthy.summary["peak_simultaneous_tracks"] == 2
    )
    reborn = diagnose(
        table({1: (0, run[:40]), 3: (45, run[45:]), 2: (0, run + np.array([0.0, 3.0]))}, 120),
        fps=FPS,
    )
    assert reborn.summary["tracks"] == 3 and reborn.summary["identity_churn"] == 1

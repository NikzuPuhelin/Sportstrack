"""Regression gate: the full simulated NFL-style play, scored against exact ground truth.

If a change to detection, association, fusion or filtering makes players swap IDs in a pile,
lose a tagged player or the ball, jitter, or jump, this fails.  The thresholds sit a little behind
what the tracker achieves today (see README, "Multi-target evaluation").
"""

import pytest

from sportstrack.config import Config
from sportstrack.evaluation.benchmark import run_football, score_football
from sportstrack.football import FootballScene


@pytest.fixture(scope="module")
def report():
    scene = FootballScene(seed=1, difficulty="normal", duration_s=9.0)
    return score_football(run_football(scene, Config()))


def test_all_24_people_keep_their_identity(report):
    p = report["people"]
    assert p["identities"] == 24  # 22 players + 2 officials
    assert p["id_switches"] == 0
    assert p["identities_fully_tracked"] == 24  # each followed >= 98 % of the time, no switch
    assert p["min_coverage"] >= 0.98
    assert p["IDF1"] >= 0.99 and p["MOTA"] >= 0.98
    assert p["fragmentations"] <= 2


def test_collisions_do_not_swap_anyone(report):
    p = report["people"]
    assert p["contact_episodes"] >= 15  # the play really does have bodies in contact
    assert p["id_switches_in_contact"] == 0


def test_few_ghosts(report):
    p = report["people"]
    assert p["false_positives"] <= 60  # of ~6500 reported person-frames


def test_people_do_not_jitter_or_jump(report):
    j = report["people"]["jitter"]
    assert j["jitter_median"] <= 0.03 and j["jitter_worst"] <= 0.05  # metres
    assert j["rmse_median"] <= 0.06
    assert j["jump_frames"] == 0
    assert j["speed_spikes"] <= 10


def test_both_balls_are_followed_to_the_end(report):
    b = report["ball"]
    assert b["identities"] == 2
    assert b["id_switches"] == 0 and b["fragmentations"] == 0
    assert b["IDF1"] >= 0.98
    assert b["min_coverage"] >= 0.98  # including the stretch hidden in the pile
    assert b["jitter"]["rmse_median"] <= 0.12

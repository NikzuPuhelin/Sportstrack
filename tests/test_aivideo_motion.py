"""The movement read from the tracking: one clip's YOLO pose tracks -> speeds, directions, gaits, the ball, how
complete the skeletons are - and the sentences, camera words and control strength made from them."""

import json

import pytest

from sportstrack.aivideo.motion import (
    analyze,
    camera_sentence,
    describe,
    load_skeletons,
    motion_record,
    movement_sentences,
    reference_strength,
    team_names,
)

FPS, N, W, H = 24.0, 97, 1024, 576


def person(pid, team, x, y, *, h=120.0, joints=17):
    """A tracked person whose hips are at (x, y): the format of a pack's skeletons.json."""
    kp = [None] * 17
    for j in range(joints):
        kp[j] = [x, y - 40.0, 0.9]
    if joints >= 13:
        kp[11], kp[12] = [x - 6.0, y, 0.9], [x + 6.0, y, 0.9]
    return {"id": pid, "team": team, "kp": kp, "bbox": [x - 25.0, y - 70.0, x + 25.0, y - 70.0 + h]}


def skeletons(paths, *, ball=None, n=N):
    """``paths``: id -> (team, f(t) -> (x, y) or None).  ``ball``: f(t) -> (x, y) or None."""
    frames = []
    for k in range(n):
        t = k / FPS
        people = []
        for pid, (team, where) in paths.items():
            xy = where(t)
            if xy is not None:
                people.append(person(pid, team, *xy))
        b = ball(t) if ball else None
        frames.append(
            {
                "frame": k,
                "t": t,
                "people": people,
                "ball": None if b is None else {"xy": list(b), "radius": 5.0, "observed": True},
            }
        )
    return {
        "format": "sportstrack-skeletons",
        "version": 1,
        "size": [W, H],
        "fps": FPS,
        "frames": frames,
    }


BODY = 120.0  # px: speeds below are in body heights per second


def test_speed_direction_and_gait_come_out_in_body_heights_per_second():
    m = analyze(
        skeletons(
            {
                1: (0, lambda t: (100 + 3.0 * BODY * t, 300)),  # running right
                2: (1, lambda t: (900 - 0.5 * BODY * t, 300)),  # walking left
                3: (1, lambda t: (500, 200 + 1.5 * BODY * t)),  # jogging down the picture
                4: (0, lambda t: (300, 300)),  # standing
            }
        )
    )
    by_id = {p.id: p for p in m.players}
    assert (
        by_id[1].gait == "running"
        and by_id[1].heading == "from left to right"
        and by_id[1].speed == pytest.approx(3.0, abs=0.05)
    )
    assert by_id[2].gait == "walking" and by_id[2].heading == "from right to left"
    assert by_id[3].gait == "jogging" and by_id[3].heading == "towards the camera"
    assert (
        by_id[4].gait == "standing almost still"
        and by_id[4].heading is None
        and by_id[4].speed == 0.0
    )
    assert all(p.seen == 1.0 and p.joints == 1.0 and p.height_px == BODY for p in m.players)
    assert m.coverage == 1.0 and m.fps == FPS and m.frames == N


def test_speeding_up_and_slowing_down_are_told_apart_from_a_steady_pace():
    m = analyze(
        skeletons(
            {
                1: (0, lambda t: (100 + (0.5 + 1.5 * t) * BODY * t, 300)),  # accelerating
                2: (0, lambda t: (100 + (5.0 - 0.6 * t) * BODY * t, 400)),  # decelerating, 5 -> 0.2
                3: (0, lambda t: (100 + 2.0 * BODY * t, 500)),  # steady
            }
        )
    )
    trend = {p.id: p.trend for p in m.players}
    assert trend == {1: "speeds up", 2: "slows down", 3: "steady"}


def test_players_in_view_for_a_moment_are_left_out_and_the_most_seen_come_first():
    m = analyze(
        skeletons(
            {
                1: (
                    0,
                    lambda t: (100 + BODY * t, 300) if t < 0.2 else None,
                ),  # 0.2 s: too short to describe
                2: (0, lambda t: (300, 300) if t < 2.0 else None),
                3: (1, lambda t: (500, 300)),
            }
        )
    )
    assert [p.id for p in m.players] == [3, 2] and m.players[1].seen < 0.6


def test_the_ball_and_incomplete_skeletons_are_measured():
    data = skeletons({1: (0, lambda t: (100, 300))}, ball=lambda t: (100 + 0.9 * H * t, 200))
    for fr in data["frames"]:  # half of the joints unknown
        fr["people"][0]["kp"][13:] = [None] * 4
        fr["people"][0]["kp"][:4] = [None] * 4
    m = analyze(data)
    assert m.ball is not None and m.ball.seen == 1.0 and m.ball.heading == "from left to right"
    assert m.ball.speed == pytest.approx(0.9, abs=0.02)
    assert m.coverage == pytest.approx(9 / 17, abs=0.01) and m.players[0].joints == pytest.approx(
        9 / 17, abs=0.01
    )


def test_nothing_tracked_is_an_empty_motion_not_an_error():
    m = analyze({})
    assert m.players == () and m.ball is None and m.coverage == 0.0 and describe(m) == []


def test_players_who_move_alike_are_described_together_and_the_fastest_on_their_own():
    m = analyze(
        skeletons(
            {
                1: (0, lambda t: (100 + 3.0 * BODY * t, 300)),
                2: (0, lambda t: (150 + 2.8 * BODY * t, 360)),
                3: (1, lambda t: (900 - (1.0 + 1.5 * t) * BODY * t, 320)),  # sprints and speeds up
                4: (1, lambda t: (600, 300)),
                5: (1, lambda t: (650, 310)),
            },
            ball=lambda t: (120 + 300 * t, 280),
        )
    )
    assert describe(m, {0: "red", 1: "orange"}) == [
        "Two players in red jerseys run from left to right.",
        "Two players in orange jerseys stand almost still.",
        "One player in an orange jersey sprints from right to left, speeding up towards the end.",
        "The ball moves from left to right.",
    ]
    # a standing player is never lumped together with a running one; without colours the players are just players
    assert describe(m)[1] == "Two players stand almost still."


def test_players_who_move_differently_are_described_one_by_one_and_never_twice():
    two_ways = analyze(
        skeletons(
            {
                1: (0, lambda t: (100 + 0.8 * BODY * t, 300)),  # walking right
                2: (1, lambda t: (900 - 0.8 * BODY * t, 300)),  # walking left
            }
        )
    )
    assert describe(two_ways, {0: "red", 1: "orange"}) == [
        "One player in a red jersey walks from left to right.",
        "One player in an orange jersey walks from right to left.",
    ]
    # players who would be described alike are one group: without colours, two teams' standing players are two players
    still = analyze(skeletons({1: (0, lambda t: (100, 300)), 2: (1, lambda t: (600, 300))}))
    assert describe(still) == ["Two players stand almost still."]
    # the fastest player, alone in their group, is described once - at their fastest, with how their pace changes
    sprint = analyze(
        skeletons(
            {
                1: (0, lambda t: (100 + (1.0 + 1.5 * t) * BODY * t, 300)),
                2: (1, lambda t: (600, 300)),
            }
        )
    )
    assert describe(sprint, {0: "red"}) == [
        "One player in a red jersey sprints from left to right, speeding up towards the end.",
        "One player stands almost still.",
    ]


def test_the_camera_words_follow_the_view_and_the_footage_speaks_for_itself():
    assert camera_sentence("follow").startswith("The camera follows")
    assert "circles" in camera_sentence("orbit:30")
    assert "behind the play" in camera_sentence("chase")
    assert camera_sentence("camera:cam2") == "The camera stands still."
    assert (
        camera_sentence("source") is None
        and camera_sentence("") is None
        and camera_sentence(None) is None
    )


def test_how_strictly_the_skeletons_are_followed_comes_from_how_well_the_clip_is_tracked():
    assert (
        reference_strength(1.0) == 1.0
        and reference_strength(0.0) == 0.7
        and reference_strength(0.5) == 0.85
    )
    assert reference_strength(None) == 1.0 and reference_strength(float("nan")) == 1.0
    assert (
        reference_strength(7.0) == 1.0 and reference_strength(-1.0) == 0.7
    )  # out of range: clamped
    assert reference_strength(0.2, explicit=0.9) == 0.9  # --conditioning-scale wins


def test_the_motion_record_and_the_sentences_a_generator_gets(tmp_path):
    data = skeletons(
        {
            1: (0, lambda t: (100 + 3.0 * BODY * t, 300)),
            2: (0, lambda t: (160 + 3.1 * BODY * t, 350)),
        }
    )
    caption = {"facts": {"teams": [{"team": 0, "name": "navy blue"}, {"team": 1}]}}
    assert team_names(caption) == {0: "navy blue"}
    record = motion_record(data, caption, "follow")
    assert (
        record["format"] == "sportstrack-motion"
        and record["parameters"]["players"][0]["gait"] == "running"
    )
    assert record["sentences"][0] == "Two players in navy blue jerseys run from left to right."
    assert record["camera"].startswith("The camera follows")

    motion = tmp_path / "motion.json"
    motion.write_text(json.dumps(record))
    sentences = movement_sentences(motion_file=motion, view_spec="follow")
    assert sentences == [*record["sentences"], record["camera"]]

    # a pack made before motion.json: worked out from skeletons.json (and caption.json for the colours)
    (tmp_path / "skeletons.json").write_text(json.dumps(data))
    (tmp_path / "caption.json").write_text(json.dumps(caption))
    assert load_skeletons(tmp_path / "skeletons.json")["fps"] == FPS
    again = movement_sentences(
        motion_file=tmp_path / "missing.json",
        skeletons_file=tmp_path / "skeletons.json",
        caption_file=tmp_path / "caption.json",
        view_spec="follow",
    )
    assert again == sentences
    # nothing to go on: nothing measured, and the footage's own camera needs no words
    assert movement_sentences(view_spec="source") == []
    assert movement_sentences(view_spec="orbit") == [camera_sentence("orbit")]
    assert load_skeletons(tmp_path / "missing.json") == {}
